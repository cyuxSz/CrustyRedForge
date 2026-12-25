#![forbid(unsafe_code)]

use redforge_core::ai_client::AiConfig;
use redforge_core::compiler::compile_candidate;
use redforge_core::contract::{Backend, Language, extract_json_object, parse_and_validate_batch};
use redforge_core::corpus::{Corpus, CorpusConfig, encode_frames};
use redforge_core::loop_engine::{
    LoopConfig, ProgressEvent, run_evolution_loop_with_progress, validate_repair_identity,
};
use redforge_core::mcp::{McpServerState, handle_jsonrpc_line};
use redforge_core::memory::EvolutionaryMemory;
use redforge_core::oracle::{BaselineOracle, ScoreWeights, run_binary_once};
use redforge_core::profiler::collect_hardware_profile;
use serde_json::json;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn e2e_dry_run_evolution_and_shrinker_rejection() {
    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    assert!(
        baseline.exists(),
        "baseline kernel missing at {}",
        baseline.display()
    );

    let tmp = std::env::temp_dir().join(format!("redforge_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tmp");

    let db_path = tmp.join("e2e_memory.db");
    let cfg = LoopConfig {
        target_name: "e2e_kv_kernel".into(),
        baseline_source: baseline.clone(),
        baseline_language: Language::Rust,
        workspace_dir: tmp.join("ws"),
        memory_db: db_path.clone(),
        generations: 1,
        beam_width: 2,
        max_repair_attempts: 1,
        convergence_min_delta: 1.0,
        warmup_runs: 1,
        bench_runs: 2,
        bench_scale: 2,
        persistent: false,
        security_profile: redforge_core::loop_engine::SecurityProfile::Strict,
        output_language: redforge_core::loop_engine::OutputLanguage::Auto,
        timeout_ms: 15_000,
        corpus: CorpusConfig {
            seed: 42,
            property_cases: 16,
            fuzz_cases: 24,
            max_payload_bytes: 512,
            custom_corpus_dir: None,
        },
        weights: ScoreWeights::default(),
    };
    let ai_cfg = AiConfig::from_env(true, None);

    let mut saw_baseline_event = false;
    let mut evaluated_events = 0usize;
    let outcome = run_evolution_loop_with_progress(&cfg, &ai_cfg, |ev| match ev {
        ProgressEvent::BaselineEstablished { .. } => saw_baseline_event = true,
        ProgressEvent::CandidateEvaluated { .. } => evaluated_events += 1,
        _ => {}
    })
    .expect("e2e evolution should succeed");

    assert!(saw_baseline_event);
    assert_eq!(evaluated_events, 2);
    assert_eq!(outcome.generations.len(), 1);
    for c in &outcome.generations[0].candidates {
        assert!(
            c.report.gate1.passed,
            "dry-run candidate {} must be bit-exact: {:?}",
            c.proposal.id, c.report.gate1.failure_reason
        );
    }

    let mem = EvolutionaryMemory::open(&db_path).expect("open e2e db");
    assert_eq!(mem.count_candidates().expect("count"), 2);

    // Now verify Gate 1 rejects a deliberately corrupted candidate and shrinks a counterexample!
    let base_code = std::fs::read_to_string(&baseline).expect("read baseline");
    let corpus = Corpus::generate(&cfg.corpus);
    let base_art = compile_candidate(
        &tmp.join("shrink_base"),
        "e2e_shrink_base",
        Language::Rust,
        Backend::Forge,
        &base_code,
        false,
    )
    .expect("compile base");

    let oracle = BaselineOracle::establish(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        Language::Rust,
        base_art.binary_bytes,
        &corpus,
        0,
        1,
        15_000,
    )
    .expect("oracle");

    let buggy_code = r#"#![forbid(unsafe_code)]
use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut len_buf = [0u8; 4];
    loop {
        match stdin.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        let mut frame = vec![0u8; len];
        stdin.read_exact(&mut frame)?;
        let out = [0u8; 24]; // deliberately wrong constant output
        stdout.write_all(&24u32.to_le_bytes())?;
        stdout.write_all(&out)?;
    }
    stdout.flush()
}
"#;

    let buggy_art = compile_candidate(
        &tmp.join("shrink_buggy"),
        "e2e_shrink_buggy",
        Language::Rust,
        Backend::Forge,
        buggy_code,
        false,
    )
    .expect("compile buggy");

    let report = oracle.evaluate_candidate(
        &buggy_art.binary_path,
        Some(&buggy_art.work_dir),
        Language::Rust,
        buggy_art.binary_bytes,
        &corpus,
        0,
        1,
        &ScoreWeights::default(),
        Vec::new(),
    );
    assert!(!report.gate1.passed);
    assert!(report.gate1.shrunk_counterexample_hex.is_some());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn compiles_candidate_inside_parent_workspace_and_forbids_unsafe() {
    // Compiling inside a subdirectory of the parent Cargo workspace must NOT collide
    let ws = repo_root().join(format!(".redforge_ws_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);

    let safe_src = r#"fn main() { println!("ok"); }"#;
    let art = compile_candidate(
        &ws.join("cand_safe"),
        "ws_safe_cand",
        Language::Rust,
        Backend::Llvm,
        safe_src,
        false,
    )
    .expect("candidate inside parent workspace must compile cleanly");
    assert!(art.binary_path.exists());
    assert!(ws.join(".shared_target").exists());

    // Even without `#![forbid(unsafe_code)]` in source, compiler-level `-F unsafe-code` must reject unsafe
    let unsafe_src = r#"fn main() { let x = 1; let p: *const i32 = &x; let _ = unsafe { *p }; }"#;
    let res = compile_candidate(
        &ws.join("cand_unsafe"),
        "ws_unsafe_cand",
        Language::Rust,
        Backend::Llvm,
        unsafe_src,
        false,
    );
    assert!(
        res.is_err(),
        "compiler-level -F unsafe-code must reject unsafe block"
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn profiler_handles_over_1mb_payload_without_pipe_deadlock() {
    let tmp = std::env::temp_dir().join(format!("redforge_prof_1mb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    // Echo kernel that outputs >1 MB back to stdout while reading >1 MB from stdin
    let echo_src = r#"use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut buf = [0u8; 65536];
    loop {
        let n = stdin.read(&mut buf)?;
        if n == 0 { break; }
        stdout.write_all(&buf[..n])?;
    }
    stdout.flush()
}
"#;
    let art = compile_candidate(
        &tmp.join("echo"),
        "rf_echo_1mb",
        Language::Rust,
        Backend::Llvm,
        echo_src,
        false,
    )
    .expect("compile echo");

    let big_payload = vec![b'A'; 1_200_000];
    let wire = encode_frames(&[big_payload]);
    assert!(wire.len() > 1_048_576);

    let prof = collect_hardware_profile(
        &art.binary_path,
        Some(&art.work_dir),
        Language::Rust,
        &wire,
        "",
        Vec::new(),
        10_000,
    );
    if Path::new("/usr/bin/time").exists() {
        assert!(
            prof.peak_rss_kb > 0,
            "expected non-zero RSS from /usr/bin/time"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn watchdog_kills_hung_binary_and_shrinker_handles_missing_frames() {
    let tmp = std::env::temp_dir().join(format!("redforge_wd_shrink_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    // 1. Watchdog test: infinite loop binary killed cleanly
    let hang_src =
        r#"fn main() { loop { std::thread::sleep(std::time::Duration::from_secs(60)); } }"#;
    let hang_art = compile_candidate(
        &tmp.join("hang"),
        "rf_hang_test",
        Language::Rust,
        Backend::Llvm,
        hang_src,
        false,
    )
    .expect("compile hang");

    let t0 = std::time::Instant::now();
    let err = run_binary_once(&hang_art.binary_path, b"", 350)
        .err()
        .expect("hung binary must time out");
    assert!(err.contains("timeout exceeded"), "unexpected error: {err}");
    assert!(
        t0.elapsed().as_millis() < 5000,
        "watchdog took too long to kill hung process"
    );

    // 2. Shrinker missing-frames test: baseline echoes every frame, candidate drops after 1st frame
    let baseline_src = r#"use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut lb = [0u8; 4];
    loop {
        match stdin.read_exact(&mut lb) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(lb) as usize;
        let mut buf = vec![0u8; len];
        stdin.read_exact(&mut buf)?;
        stdout.write_all(&lb)?;
        stdout.write_all(&buf)?;
    }
    stdout.flush()
}
"#;
    let truncating_src = r#"use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut lb = [0u8; 4];
    if stdin.read_exact(&mut lb).is_ok() {
        let len = u32::from_le_bytes(lb) as usize;
        let mut buf = vec![0u8; len];
        stdin.read_exact(&mut buf)?;
        stdout.write_all(&lb)?;
        stdout.write_all(&buf)?;
    }
    stdout.flush()
}
"#;

    let base_art = compile_candidate(
        &tmp.join("base"),
        "rf_trunc_base",
        Language::Rust,
        Backend::Llvm,
        baseline_src,
        false,
    )
    .expect("compile base");
    let trunc_art = compile_candidate(
        &tmp.join("trunc"),
        "rf_trunc_cand",
        Language::Rust,
        Backend::Llvm,
        truncating_src,
        false,
    )
    .expect("compile trunc");

    let corpus = Corpus {
        seed: 1,
        frames: vec![b"frame_one".to_vec(), b"frame_two_dropped".to_vec()],
    };
    let oracle = BaselineOracle::establish(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        Language::Rust,
        base_art.binary_bytes,
        &corpus,
        0,
        1,
        10_000,
    )
    .expect("establish oracle");

    let g1 = oracle.verify_gate1(&trunc_art.binary_path, &corpus);
    assert!(!g1.passed, "truncating candidate must fail Gate 1");
    assert!(
        g1.shrunk_counterexample_hex.is_some(),
        "shrinker must not return None when candidate emits fewer frames"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_validates_security_ignores_notifications_and_caches_oracle() {
    let tmp = std::env::temp_dir().join(format!("redforge_mcp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let db = tmp.join("mcp.db");
    let mut state = McpServerState::default();

    // 1. JSON-RPC 2.0 notification (no `id`) MUST return None
    let notif = json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}});
    assert!(handle_jsonrpc_line(&notif.to_string(), &db, &mut state).is_none());

    // 2. Security validation MUST reject forbidden ambient I/O before compiling
    let baseline = repo_root().join("examples/kernels/rust_baseline/src/main.rs");
    let bad_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "redforge_evaluate_candidate",
            "arguments": {
                "baseline_path": baseline.to_string_lossy(),
                "candidate_code": "fn main() { let _ = std::process::Command::new(\"ls\"); }",
                "language": "rust",
                "backend": "llvm",
                "record_memory": false
            }
        }
    });
    let resp = handle_jsonrpc_line(&bad_req.to_string(), &db, &mut state).expect("response");
    let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("contract_violation"),
        "MCP must reject banned token before compiling: {text}"
    );

    // 3. Oracle caching across two valid evaluations of the same baseline
    let good_code = std::fs::read_to_string(&baseline).expect("read baseline");
    let good_req = |id: u64| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "redforge_evaluate_candidate",
                "arguments": {
                    "baseline_path": baseline.to_string_lossy(),
                    "candidate_code": good_code,
                    "language": "rust",
                    "backend": "llvm",
                    "record_memory": false
                }
            }
        })
    };

    let r1 = handle_jsonrpc_line(&good_req(2).to_string(), &db, &mut state).expect("r1");
    let t1 = r1["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        t1.contains("\"oracle_cached\": false"),
        "first call populates cache: {t1}"
    );
    assert_eq!(state.cache_hits, 0);

    let r2 = handle_jsonrpc_line(&good_req(3).to_string(), &db, &mut state).expect("r2");
    let t2 = r2["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        t2.contains("\"oracle_cached\": true"),
        "second call must hit cache: {t2}"
    );
    assert_eq!(state.cache_hits, 1);

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(".redforge_mcp_tmp");
}

#[test]
fn memory_deduplicates_rules_and_contract_extracts_fenced_json() {
    let mem = EvolutionaryMemory::open(Path::new(":memory:")).expect("mem");
    mem.record_verified_rule(
        "k",
        "rust",
        "rust",
        "zero_copy",
        "no alloc",
        10.0,
        20.0,
        15.0,
    )
    .expect("r1");
    mem.record_verified_rule(
        "k",
        "rust",
        "rust",
        "zero_copy",
        "no alloc",
        25.0,
        40.0,
        30.0,
    )
    .expect("r2");
    let rules = mem.top_rules(10).expect("top");
    assert_eq!(rules.len(), 1, "identical verified rules must deduplicate");
    assert!((rules[0].score_delta - 25.0).abs() < 0.01);

    let fenced = "Here is the JSON:\n```json\n{\"generation\":1,\"candidates\":[{\"id\":\"P1\",\"language\":\"rust\",\"backend\":\"llvm\",\"strategy\":\"clean\",\"hypothesis\":\"fast {braces} inside string\",\"invariants\":[\"exact\"],\"source_code\":\"fn main() { let _ = 1 + 2; }\"}]}\n```\nExtra trailing {noise}";
    let extracted = extract_json_object(fenced);
    let batch = parse_and_validate_batch(extracted, false).expect("valid fenced json");
    assert_eq!(batch.candidates.len(), 1);

    // Repair identity guard must reject Blood -> Rust silent drift
    let orig = batch.candidates[0].clone();
    let mut drifted = orig.clone();
    drifted.language = Language::Blood;
    drifted.backend = Backend::Blood;
    assert!(validate_repair_identity(&orig, &drifted).is_err());
}
