#![forbid(unsafe_code)]

//! Checks that a result can be believed: every installed language really competes, and a
//! candidate cannot flood, exhaust or touch the host in any of the ways it gets executed.

use redforge_core::arena::{ArenaConfig, ArenaReport, run_arena};
use redforge_core::compiler::{CompileArtifact, ToolchainStatus, compile_candidate_with_toolchain};
use redforge_core::contract::{Backend, Language, SecurityProfile};
use redforge_core::corpus::{Corpus, CorpusConfig, encode_frames};
use redforge_core::oracle::{BaselineOracle, Gate1Result, RunPolicy, ScoreWeights};
use redforge_core::oracle::{run_binary_once, run_binary_once_with_policy};
use redforge_core::profiler::collect_hardware_profile;
use redforge_core::sandbox::sandbox_status;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A directory under the system temp folder that is removed when the test ends.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("redforge_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn kernels() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/kernels")
}

fn compile(
    dir: &Path,
    name: &str,
    language: Language,
    source: &str,
    tc: &ToolchainStatus,
    allow_unsafe: bool,
) -> CompileArtifact {
    let backend = match language {
        Language::Zig => Backend::ZigFast,
        Language::Rust => Backend::Llvm,
        _ if tc.clang_available => Backend::Clang,
        _ => Backend::Gcc,
    };
    compile_candidate_with_toolchain(
        &dir.join(name),
        name,
        language,
        backend,
        source,
        tc,
        allow_unsafe,
    )
    .unwrap_or_else(|e| panic!("{name} must compile: {e}"))
}

/// Echoes every frame. `@EDIT@` is where a test plants the behavior it wants to see rejected.
const C_ECHO: &str = r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    uint8_t h[4];
    while (fread(h, 1, 4, stdin) == 4) {
        uint32_t n = (uint32_t)h[0] | (uint32_t)h[1] << 8 | (uint32_t)h[2] << 16 | (uint32_t)h[3] << 24;
        uint8_t *p = malloc((size_t)n + 1);
        if (!p || fread(p, 1, n, stdin) != n) return 1;
        @EDIT@
        fwrite(h, 1, 4, stdout);
        fwrite(p, 1, n, stdout);
        free(p);
    }
    return 0;
}
"#;

struct EchoBench {
    dir: TempDir,
    tc: ToolchainStatus,
    corpus: Corpus,
    oracle: BaselineOracle,
}

impl EchoBench {
    /// `None` when the host has no C compiler.
    fn new(name: &str) -> Option<Self> {
        let tc = ToolchainStatus::detect();
        if !tc.clang_available && !tc.gcc_available {
            return None;
        }
        let dir = TempDir::new(name);
        let art = compile(
            &dir.0,
            "base",
            Language::C,
            &C_ECHO.replace("@EDIT@", ""),
            &tc,
            true,
        );
        let corpus = Corpus::from_frames(
            7,
            vec![
                b"plain".to_vec(),
                b"has a Z inside".to_vec(),
                b"tail".to_vec(),
            ],
        );
        let oracle = BaselineOracle::establish(
            &art.binary_path,
            Some(&art.work_dir),
            Language::C,
            art.binary_bytes,
            &corpus,
            0,
            1,
            60_000,
        )
        .expect("oracle");
        Some(Self {
            dir,
            tc,
            corpus,
            oracle,
        })
    }

    fn gate1(&self, language: Language, source: &str) -> Gate1Result {
        let art = compile(&self.dir.0, "cand", language, source, &self.tc, false);
        self.oracle
            .verify_gate1_with_policy(art.gate1_binary(), &self.corpus, language, true)
    }

    fn rejection(&self, language: Language, source: &str) -> String {
        let result = self.gate1(language, source);
        assert!(!result.passed, "the candidate must be rejected");
        result
            .failure_reason
            .expect("a rejection carries its reason")
    }
}

#[test]
fn arena_with_a_relative_workspace_verifies_every_installed_language() {
    let tc = ToolchainStatus::detect();
    let source = |file: &str| kernels().join(file);
    let baseline = source("rust_baseline/src/main.rs");
    let mut entries = vec![(Language::Rust, Some(Backend::Llvm), baseline.clone())];
    if tc.blood_available {
        entries.push((
            Language::Blood,
            None,
            source("blood_candidate/src/main.blood"),
        ));
    }
    if tc.zig_available {
        entries.push((Language::Zig, None, source("zig_candidate/src/main.zig")));
    }
    if tc.go_available {
        entries.push((Language::Go, None, source("go_candidate/src/main.go")));
    }
    if tc.clang_available || tc.gcc_available {
        entries.push((Language::C, None, source("c_candidate/src/main.c")));
        entries.push((Language::Cpp, None, source("cpp_candidate/src/main.cpp")));
    }

    // Relative on purpose, like the CLI default: compilers run inside the workspace, so an
    // output path that is relative too would be resolved twice.
    let workspace = PathBuf::from(format!(
        "../../target/relative_arena_{}",
        std::process::id()
    ));
    assert!(workspace.is_relative());
    let report = run_arena(
        &ArenaConfig {
            target_name: "relative_workspace".into(),
            baseline_source: baseline,
            baseline_language: Language::Rust,
            languages: Vec::new(),
            workspace_dir: workspace.clone(),
            security_profile: SecurityProfile::Strict,
            max_repair_attempts: 0,
            warmup_runs: 0,
            bench_runs: 1,
            bench_scale: 1,
            timeout_ms: 60_000,
            corpus: CorpusConfig {
                seed: 42,
                property_cases: 8,
                fuzz_cases: 8,
                max_payload_bytes: 256,
                custom_corpus_dir: None,
                profile: Default::default(),
            },
            weights: ScoreWeights::default(),
        },
        &entries,
        None,
        None,
    )
    .expect("arena");
    let _ = std::fs::remove_dir_all(&workspace);

    assert_eq!(report.entries.len(), entries.len());
    assert_eq!(report.failures(), Vec::<String>::new());
}

#[test]
fn arena_keeps_failed_requests_without_substituting_the_baseline() {
    use redforge_core::contract::CandidateProposal;
    use redforge_core::proposer::{Challenge, Proposer, Repair, RunTokenTracker};
    struct Fails;
    impl Proposer for Fails {
        fn rewrite(
            &self,
            _: &Challenge<'_>,
            _: &RunTokenTracker,
        ) -> Result<CandidateProposal, String> {
            Err("generation unavailable".into())
        }
        fn repair(&self, _: &Repair<'_>, _: &RunTokenTracker) -> Result<CandidateProposal, String> {
            unreachable!()
        }
    }
    let dir = TempDir::new("arena_requests");
    let cfg = ArenaConfig {
        target_name: "requests".into(),
        baseline_source: kernels().join("rust_baseline/src/main.rs"),
        baseline_language: Language::Rust,
        languages: vec![Language::Rust, Language::Zig],
        workspace_dir: dir.0.join("ws"),
        security_profile: SecurityProfile::Strict,
        max_repair_attempts: 0,
        warmup_runs: 0,
        bench_runs: 1,
        bench_scale: 1,
        timeout_ms: 60_000,
        corpus: CorpusConfig::default(),
        weights: ScoreWeights::default(),
    };
    let report =
        redforge_core::arena::run_arena_with_policy(&cfg, &[], None, Some(&Fails), true).unwrap();
    assert_eq!(report.entries.len(), 2);
    assert_eq!(report.failures().len(), 2);
    assert!(report.failures()[0].contains("generation unavailable"));
    assert_eq!(report.entries[1].language, Language::Zig);
    assert!(report.winner_id.is_none());
    let missing = dir.0.join("missing.rs");
    let report = run_arena(&cfg, &[(Language::Rust, None, missing)], None, None).unwrap();
    assert_eq!(report.entries.len(), 1);
    assert!(report.failures()[0].contains("missing.rs"));
}

#[test]
fn a_stopped_arena_keeps_what_it_measured_and_names_no_winner() {
    use redforge_core::arena::{ArenaProgress, CANCELLED, run_arena_cancellable};
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = TempDir::new("arena_stop");
    let (slow, program) = (dir.0.join("slow.rs"), dir.0.join("echo.rs"));
    std::fs::write(&slow, slow_echo()).unwrap();
    std::fs::write(&program, echo_program("")).unwrap();
    let cfg = ArenaConfig {
        target_name: "stop".into(),
        baseline_source: slow,
        baseline_language: Language::Rust,
        languages: vec![],
        workspace_dir: dir.0.join("ws"),
        security_profile: SecurityProfile::Strict,
        max_repair_attempts: 0,
        warmup_runs: 1,
        bench_runs: 15,
        bench_scale: 1,
        timeout_ms: 60_000,
        corpus: CorpusConfig::default(),
        weights: ScoreWeights::default(),
    };
    let entries = vec![(Language::Rust, None, program); 3];
    let cancel = AtomicBool::new(false);
    let seen = RefCell::new(Vec::new());
    let report = run_arena_cancellable(&cfg, &entries, None, None, &cancel, |event| {
        seen.borrow_mut().push(match event {
            ArenaProgress::Started { total } => format!("0/{total}"),
            ArenaProgress::EntryStarted { id, .. } => id,
            ArenaProgress::EntryFinished { done, total, entry } => {
                cancel.store(true, Ordering::Relaxed);
                format!("{done}/{total} {}", entry.id)
            }
        });
    })
    .expect("what was measured is kept");
    assert_eq!(
        seen.into_inner(),
        ["0/3", "P1", "1/3 P1", "2/3 P2", "3/3 P3"]
    );
    assert!(
        report.entries[0].score_delta > 0.0,
        "it would have won: {:?}",
        report.entries[0]
    );
    for skipped in &report.entries[1..] {
        assert_eq!(skipped.error.as_deref(), Some(CANCELLED));
    }
    let best = &report.best_by_goal;
    assert!(report.winner_id.is_none() && best.time.is_none());
    assert!(best.memory.is_none() && best.size.is_none());
    assert!(!report.to_markdown().contains("the original"));
    cancel.store(false, Ordering::Relaxed);
    let before_the_second_duel =
        run_arena_cancellable(&cfg, &entries[..1], None, None, &cancel, |event| {
            if matches!(event, ArenaProgress::EntryFinished { .. }) {
                cancel.store(true, Ordering::Relaxed);
            }
        })
        .expect("what was measured is kept");
    let leader = &before_the_second_duel.entries[0];
    assert!(leader.duel.is_some() && before_the_second_duel.was_stopped());
    assert!(before_the_second_duel.winner_id.is_none());
    let early = run_arena_cancellable(&cfg, &entries, None, None, &cancel, |_| {});
    assert_eq!(early.err().as_deref(), Some(CANCELLED));
}

#[test]
fn arena_report_says_why_an_entry_was_not_verified() {
    let dir = TempDir::new("arena_failures");
    let broken = dir.0.join("broken.rs");
    std::fs::write(&broken, "fn main() { this_does_not_exist_anywhere(); }").expect("write");
    let report = run_arena(
        &ArenaConfig {
            target_name: "failures".into(),
            baseline_source: kernels().join("rust_baseline/src/main.rs"),
            baseline_language: Language::Rust,
            languages: Vec::new(),
            workspace_dir: dir.0.join("ws"),
            security_profile: SecurityProfile::Strict,
            max_repair_attempts: 0,
            warmup_runs: 0,
            bench_runs: 1,
            bench_scale: 1,
            timeout_ms: 60_000,
            corpus: CorpusConfig::default(),
            weights: ScoreWeights::default(),
        },
        &[(Language::Rust, Some(Backend::Llvm), broken)],
        None,
        None,
    )
    .expect("arena");
    assert_eq!(report.failures().len(), 1);
    let md = report.to_markdown();
    assert!(md.contains("Not verified:"), "{md}");
    assert!(md.contains("this_does_not_exist_anywhere"), "{md}");
}

/// Copies its input to its output. `extra` runs in between and can touch `data`.
fn echo_program(extra: &str) -> String {
    format!(
        "use std::io::{{Read, Write}};\nfn main() {{\n    let mut data = Vec::new();\n    \
         std::io::stdin().lock().read_to_end(&mut data).unwrap();\n    {extra}\n    \
         std::io::stdout().lock().write_all(&data).unwrap();\n}}\n"
    )
}

fn slow_echo() -> String {
    echo_program(
        "for _ in 0..40 { for b in data.iter_mut() { *b = std::hint::black_box(*b).reverse_bits(); } }",
    )
}

fn arena_between(dir: &TempDir, baseline: &str, candidate: &str) -> ArenaReport {
    let (base, cand) = (dir.0.join("base.rs"), dir.0.join("cand.rs"));
    std::fs::write(&base, baseline).expect("write baseline");
    std::fs::write(&cand, candidate).expect("write candidate");
    run_arena(
        &ArenaConfig {
            target_name: "duel".into(),
            baseline_source: base,
            baseline_language: Language::Rust,
            languages: Vec::new(),
            workspace_dir: dir.0.join("ws"),
            security_profile: SecurityProfile::Strict,
            max_repair_attempts: 0,
            warmup_runs: 1,
            bench_runs: 15,
            bench_scale: 1,
            timeout_ms: 60_000,
            corpus: CorpusConfig::default(),
            weights: ScoreWeights::default(),
        },
        // The default backend, like the baseline: another one changes the size of the binary.
        &[(Language::Rust, None, cand)],
        None,
        None,
    )
    .expect("arena")
}

#[test]
fn a_program_does_not_win_against_itself() {
    let dir = TempDir::new("duel_self");
    let source = echo_program("");
    let report = arena_between(&dir, &source, &source);
    assert_eq!(report.failures(), Vec::<String>::new());
    assert_eq!(report.winner_id, None, "{}", report.to_markdown());
    assert!(report.best_by_goal.time.is_none());
}

#[test]
fn caching_the_same_work_does_not_win_the_duel() {
    let dir = TempDir::new("duel_cache");
    let program = |cache: bool| {
        let body = r#"
            fn solve(frame: &[u8]) -> u64 {
                let mut sum = 0u64;
                for _ in 0..4 {
                    for &byte in frame {
                        sum = sum.wrapping_mul(31).wrapping_add(u64::from(byte));
                    }
                }
                sum
            }
            @MAP@
            let mut input = data.as_slice();
            let mut output = Vec::new();
            while !input.is_empty() {
                let n = u32::from_le_bytes(input[..4].try_into().unwrap()) as usize;
                let frame = &input[4..4+n];
                let answer = @ANSWER@;
                output.extend_from_slice(&8u32.to_le_bytes());
                output.extend_from_slice(&answer.to_le_bytes());
                input = &input[4+n..];
            }
            data = output;
        "#;
        let (map, answer) = if cache {
            (
                "let mut saved = std::collections::HashMap::new();",
                "*saved.entry(frame.to_vec()).or_insert_with(|| solve(frame))",
            )
        } else {
            ("", "solve(frame)")
        };
        echo_program(&body.replace("@MAP@", map).replace("@ANSWER@", answer))
    };
    let report = arena_between(&dir, &program(false), &program(true));
    assert!(report.failures().is_empty(), "{}", report.to_markdown());
    assert!(
        report.best_by_goal.time.is_none(),
        "{}",
        report.to_markdown()
    );
    assert!(report.winner_id.is_none(), "{}", report.to_markdown());
}

#[test]
fn a_steady_gain_wins_and_says_by_how_much() {
    let dir = TempDir::new("duel_gain");
    let report = arena_between(&dir, &slow_echo(), &echo_program(""));
    let duel = report.entries[0].duel.as_ref().expect("the entry duelled");
    assert!(duel.speedup.low > 1.5, "{duel:?}");
    assert_eq!(report.winner_id.as_deref(), Some("P1"));
    assert_eq!(report.best_by_goal.time.as_deref(), Some("P1"));
}

#[test]
fn a_candidate_that_only_knows_the_search_inputs_is_caught() {
    let dir = TempDir::new("duel_memorized");
    let seen = Corpus::generate(&CorpusConfig::default())
        .unwrap()
        .encode_wire()
        .len();
    let cheat = echo_program(&format!(
        "if data.len() != {seen} {{ let last = data.len() - 1; data[last] ^= 1; }}"
    ));
    let report = arena_between(&dir, &echo_program(""), &cheat);
    let failures = report.failures();
    assert_eq!(failures.len(), 1, "{}", report.to_markdown());
    assert!(failures[0].contains("had not seen"), "{failures:?}");
    assert_eq!(report.winner_id, None);
}

#[test]
fn a_candidate_that_never_stops_printing_is_killed_early() {
    let Some(bench) = EchoBench::new("flood") else {
        return;
    };
    let t0 = Instant::now();
    let reason = bench.rejection(
        Language::C,
        &C_ECHO.replace("@EDIT@", "for (;;) fwrite(p, 1, n, stdout);"),
    );
    assert!(reason.contains("stdout exceeded"), "{reason}");
    assert!(
        t0.elapsed() < Duration::from_secs(50),
        "must not wait for the deadline"
    );
}

#[test]
fn memory_is_capped_for_sanitizer_and_zig_builds_too() {
    let Some(bench) = EchoBench::new("memory") else {
        return;
    };
    if sandbox_status().label == "none" {
        return;
    }
    // 3 GiB in 64 MiB pieces, every page touched, above the 2 GiB a candidate may use.
    let hog = "for (int i = 0; i < 48; i++) { char *q = malloc(64u << 20); if (!q) return 3; memset(q, i + 1, 64u << 20); __asm__(\"\" : : \"r\"(q)); }";
    let reason = bench.rejection(Language::C, &C_ECHO.replace("@EDIT@", hog));
    assert!(reason.contains("non-zero exit"), "{reason}");

    if bench.tc.zig_available {
        let zig_hog = r#"const std = @import("std");
pub fn main() !void {
    var i: usize = 0;
    while (i < 48) : (i += 1) {
        const block = try std.heap.page_allocator.alloc(u8, 64 << 20);
        @memset(block, 1);
        std.mem.doNotOptimizeAway(block.ptr);
    }
}
"#;
        let reason = bench.rejection(Language::Zig, zig_hog);
        assert!(reason.contains("OutOfMemory"), "{reason}");
    }
}

/// Tests that need a missing tool return early. CI sets this variable so that none of them can.
#[test]
fn required_tools_are_installed() {
    if std::env::var_os("REDFORGE_REQUIRE_TOOLS").is_none() {
        return;
    }
    let tc = ToolchainStatus::detect();
    let missing: Vec<_> = [
        ("blood", tc.blood_available),
        ("forge", tc.forge_available),
        ("zig", tc.zig_available),
        ("clang", tc.clang_available),
        ("gcc", tc.gcc_available),
        ("go", tc.go_available),
        ("GNU time", tc.gnu_time_available),
        ("bubblewrap", sandbox_status().label == "bwrap+prlimit"),
    ]
    .into_iter()
    .filter_map(|(name, found)| (!found).then_some(name))
    .collect();
    assert!(missing.is_empty(), "missing: {missing:?}");
}

#[test]
fn stateful_counterexamples_replay_in_order() {
    let Some(bench) = EchoBench::new("shrink_state") else {
        return;
    };
    let source = C_ECHO.replace(
        "@EDIT@",
        "
        static int armed;
        if (armed && n && memchr(p, 'Z', n)) p[0] ^= 1;
        if (n && memchr(p, 'p', n)) armed = 1;
    ",
    );
    let art = compile(
        &bench.dir.0,
        "stateful",
        Language::C,
        &source,
        &bench.tc,
        false,
    );
    let result =
        bench
            .oracle
            .verify_gate1_with_policy(art.gate1_binary(), &bench.corpus, Language::C, true);
    assert!(!result.passed);
    assert!(result.shrunk_counterexample_hex.is_none());
    let sequence = result.shrunk_counterexample_sequence_hex.unwrap();
    assert_eq!(sequence, ["70", "5a"]);
    let frames: Vec<_> = sequence.iter().map(|s| hex::decode(s).unwrap()).collect();
    let check = |frames: &[Vec<u8>]| {
        let input = encode_frames(frames);
        let output = run_binary_once_with_policy(
            art.gate1_binary(),
            &input,
            10_000,
            RunPolicy::for_gate1(Language::C, true),
        )
        .unwrap();
        output.stdout != input
    };
    assert!(check(&frames));
    assert!(!check(&frames[..1]));
    assert!(!check(&frames[1..]));
}

#[test]
fn generated_boundaries_can_be_replaced_but_user_inputs_cannot() {
    let Some(bench) = EchoBench::new("baseline_edge") else {
        return;
    };
    let source = C_ECHO.replace(
        "@EDIT@",
        "if (n == 254 && p[0] == 'a') { free(p); return 2; }",
    );
    let art = compile(
        &bench.dir.0,
        "original",
        Language::C,
        &source,
        &bench.tc,
        true,
    );
    let establish = |inputs: &Corpus| {
        BaselineOracle::establish(
            &art.binary_path,
            None,
            Language::C,
            art.binary_bytes,
            inputs,
            0,
            1,
            10_000,
        )
    };
    let generated = Corpus::generate(&CorpusConfig {
        property_cases: 4,
        fuzz_cases: 4,
        ..Default::default()
    })
    .unwrap();
    let oracle = establish(&generated).unwrap();
    assert_eq!(oracle.expected_frames.len(), generated.frames.len());
    assert!(!oracle.expected_frames.contains(&vec![b'a'; 254]));
    assert!(oracle.verify_gate1(&art.binary_path, &generated).passed);
    assert!(establish(&Corpus::from_frames(7, vec![vec![b'a'; 254]])).is_err());
}

#[test]
fn the_counterexample_of_a_sanitizer_build_is_a_real_one() {
    let Some(bench) = EchoBench::new("shrink_asan") else {
        return;
    };
    // Wrong only when the frame holds a 'Z'; the smallest input that shows it is that byte.
    let result = bench.gate1(
        Language::C,
        &C_ECHO.replace("@EDIT@", "if (n && memchr(p, 'Z', n)) p[0] ^= 1;"),
    );
    assert!(!result.passed);
    assert_eq!(result.shrunk_counterexample_hex.as_deref(), Some("5a"));
    assert!(result.shrunk_counterexample_sequence_hex.is_none());
}

#[test]
fn neither_a_run_nor_a_profile_can_write_to_the_host() {
    if !sandbox_status().label.starts_with("bwrap") {
        return;
    }
    let tc = ToolchainStatus::detect();
    if !tc.clang_available && !tc.gcc_available {
        return;
    }
    let dir = TempDir::new("isolation");
    let marker = dir.0.join("escaped");
    let source = format!(
        "#include <stdio.h>\nint main(void) {{ FILE *f = fopen(\"{}\", \"w\"); if (f) {{ fputs(\"x\", f); fclose(f); }} return 0; }}\n",
        marker.display()
    );
    let art = compile(&dir.0, "writer", Language::C, &source, &tc, true);

    run_binary_once(&art.binary_path, b"", 10_000).expect("run");
    assert!(!marker.exists(), "a verification run wrote to the host");

    let profile = collect_hardware_profile(
        &art.binary_path,
        None,
        Language::C,
        b"",
        "",
        Vec::new(),
        10_000,
    );
    assert!(!marker.exists(), "a profiling run wrote to the host");
    if tc.gnu_time_available {
        assert!(
            profile.peak_rss_kb > 0,
            "Peak RSS is still measured inside the sandbox"
        );
    }
}

#[test]
fn a_run_sees_the_system_and_itself_and_nothing_else() {
    if !sandbox_status().label.starts_with("bwrap") {
        return;
    }
    let tc = ToolchainStatus::detect();
    if !tc.clang_available && !tc.gcc_available {
        return;
    }
    let dir = TempDir::new("visible");
    let private = dir.0.join("private.txt");
    std::fs::write(&private, "x").expect("write");
    let home = std::env::var("HOME").expect("HOME");
    let paths = [
        private.display().to_string(),
        dir.0.display().to_string(),
        home,
        "/etc/passwd".into(),
        "/tmp".into(),
    ];
    let checks: String = paths
        .iter()
        .map(|p| format!("if (access(\"{p}\", R_OK) == 0) puts(\"{p}\");\n"))
        .collect();
    // The directory of the binary exists as a mount point, so listing it must show only the binary.
    let source = format!(
        r#"#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int main(int argc, char **argv) {{
{checks}
    char dir[4096]; strncpy(dir, argv[0], sizeof dir - 1); *strrchr(dir, '/') = 0;
    DIR *d = opendir(dir); struct dirent *e;
    while (d && (e = readdir(d))) if (e->d_name[0] != '.' && !strstr(argv[0], e->d_name)) puts(e->d_name);
    FILE *f = fopen("/new", "w"); if (f) puts("the root can be written");
    return argc - 1;
}}
"#
    );
    let art = compile(&dir.0, "looker", Language::C, &source, &tc, true);
    let out = run_binary_once(&art.binary_path, b"", 10_000).expect("run");
    let mount_points = [dir.0.display().to_string(), "/tmp".into()];
    let seen: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| !mount_points.iter().any(|m| m == line))
        .map(str::to_string)
        .collect();
    assert!(seen.is_empty(), "the candidate could read {seen:?}");
}

#[test]
fn an_ordinary_run_is_unaffected_by_the_limits() {
    let Some(bench) = EchoBench::new("ordinary") else {
        return;
    };
    let art = compile(
        &bench.dir.0,
        "echo",
        Language::C,
        &C_ECHO.replace("@EDIT@", ""),
        &bench.tc,
        false,
    );
    let wire = encode_frames(&[vec![7u8; 3 * 1024 * 1024]]);
    let out = run_binary_once_with_policy(
        art.gate1_binary(),
        &wire,
        60_000,
        RunPolicy::for_gate1(Language::C, true),
    )
    .expect("a 3 MiB frame is fine");
    assert_eq!(out.stdout, wire);
}
