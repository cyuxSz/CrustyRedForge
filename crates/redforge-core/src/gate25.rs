#![forbid(unsafe_code)]

//! Gate 2.5 — Automated Compiler Flag & Profile-Guided Optimization (PGO) Sweep (no raw assembly).
//!
//! Once a logical champion passes Gate 1 & Gate 2, Gate 2.5 evaluates safe recompilation
//! permutations on the exact same source code and re-verifies the immutable SHA-256 oracle after
//! every permutation:
//! 1. `default_release`   — `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`
//! 2. `target_cpu_native` — unlocks host AVX2 / AVX-512 / NEON safely (`-C target-cpu=native`)
//! 3. `lto_fat_native`    — cross-module inlining (`lto = "fat"`, `panic = "abort"`, `target-cpu=native`)
//! 4. `pgo_native`        — 2-stage Profile-Guided Optimization trained strictly on the deterministic +
//!    adversarial corpus (`-C profile-generate` → `llvm-profdata merge` → `-C profile-use`), skipped
//!    gracefully when `llvm-profdata` is not installed on the host.

use crate::compiler::{
    ToolchainStatus, count_compiler_warnings, probe_forge, strip_secret_env_vars,
};
use crate::contract::{Backend, CandidateProposal, Language, validate_candidate};
use crate::corpus::{Corpus, CorpusConfig};
use crate::loop_engine::SecurityProfile;
use crate::oracle::{BaselineOracle, ScoreWeights};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate25Config {
    pub target_name: String,
    pub source_path: PathBuf,
    pub workspace_dir: PathBuf,
    pub security_profile: SecurityProfile,
    pub corpus: CorpusConfig,
    pub warmup_runs: usize,
    pub bench_runs: usize,
    pub bench_scale: usize,
    pub timeout_ms: u64,
    pub weights: ScoreWeights,
    /// Attempt PGO sweep if `llvm-profdata` is detected on the host.
    pub enable_pgo: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate25VariantResult {
    pub profile_id: String,
    pub rustflags: String,
    pub cargo_lto: String,
    pub panic_mode: String,
    pub gate1_passed: bool,
    pub skipped: bool,
    pub compile_ms: f64,
    pub median_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub speedup_vs_default: Option<f64>,
    pub peak_rss_kb: Option<u64>,
    pub binary_bytes: Option<u64>,
    pub warning_count: u32,
    pub score_delta: f64,
    pub output_sha256: Option<String>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate25SweepReport {
    pub target_name: String,
    pub security_profile: SecurityProfile,
    pub corpus_profile: String,
    pub corpus_frames: usize,
    pub bench_scale: usize,
    pub oracle_sha256: String,
    pub llvm_profdata_path: Option<String>,
    pub variants: Vec<Gate25VariantResult>,
    pub winner_profile: Option<String>,
    pub recommended_rustflags: Option<String>,
}

impl Gate25SweepReport {
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "## CrustyRedForge Gate 2.5 Recompilation & PGO Sweep — `{}` (`{}` · `{}` · {} frames × {})\n\n",
            self.target_name,
            self.security_profile.as_str(),
            self.corpus_profile,
            self.corpus_frames,
            self.bench_scale
        ));
        md.push_str(&format!(
            "- **Oracle SHA-256:** `{}`\n- **llvm-profdata:** `{}`\n",
            &self.oracle_sha256[..16.min(self.oracle_sha256.len())],
            self.llvm_profdata_path
                .as_deref()
                .unwrap_or("not installed (PGO skipped)")
        ));
        if let Some(w) = &self.winner_profile {
            md.push_str(&format!("- **Winner Profile:** `{w}`\n"));
        }
        md.push('\n');
        md.push_str(
            "| Profile | LTO | Gate 1 | Median | Speedup | Peak RSS | Binary | Score | Notes |\n",
        );
        md.push_str("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n");
        for v in &self.variants {
            let gate = if v.skipped {
                "SKIPPED"
            } else if v.gate1_passed {
                "BIT-EXACT ✓"
            } else {
                "FAIL ✗"
            };
            let med = v
                .median_ms
                .map(|m| format!("{m:.3} ms"))
                .unwrap_or_else(|| "—".into());
            let spd = v
                .speedup_vs_default
                .map(|s| format!("**{s:.2}x**"))
                .unwrap_or_else(|| "—".into());
            let rss = v
                .peak_rss_kb
                .map(|r| format!("{r} KB"))
                .unwrap_or_else(|| "—".into());
            let bin = v
                .binary_bytes
                .map(|b| format!("{b} B"))
                .unwrap_or_else(|| "—".into());
            let note = v.notes.as_deref().unwrap_or("—");
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {} | {} | {} | {} | `{:+.1}` | {} |\n",
                v.profile_id, v.cargo_lto, gate, med, spd, rss, bin, v.score_delta, note
            ));
        }
        md
    }
}

/// Locates `llvm-profdata` in `PATH`, versioned system installs (`llvm-profdata-18`/`19`/`17`),
/// or inside the active `rustc --print sysroot` `llvm-tools` component.
pub fn find_llvm_profdata() -> Option<PathBuf> {
    for candidate in [
        "llvm-profdata",
        "llvm-profdata-19",
        "llvm-profdata-18",
        "llvm-profdata-17",
    ] {
        if let Ok(out) = Command::new(candidate).arg("--version").output()
            && out.status.success()
        {
            return Some(PathBuf::from(candidate));
        }
    }
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        let lib_dir = sysroot.join("lib").join("rustlib");
        if let Ok(entries) = fs::read_dir(lib_dir) {
            for e in entries.flatten() {
                let bin = e.path().join("bin").join(if cfg!(windows) {
                    "llvm-profdata.exe"
                } else {
                    "llvm-profdata"
                });
                if bin.is_file() {
                    return Some(bin);
                }
            }
        }
    }
    None
}

struct FlagBuildSpec<'a> {
    crate_name: &'a str,
    lto: &'a str,
    panic_mode: &'a str,
    extra_rustflags: &'a str,
    allow_unsafe: bool,
}

fn compile_rust_with_flags(
    work_dir: &Path,
    shared_target: &Path,
    source_code: &str,
    spec: &FlagBuildSpec<'_>,
) -> Result<(PathBuf, u64, f64, u32), String> {
    fs::create_dir_all(work_dir.join("src")).map_err(|e| e.to_string())?;
    let cargo_toml = format!(
        "[workspace]\n\n[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\nlto = \"{lto}\"\ncodegen-units = 1\npanic = \"{panic}\"\nstrip = true\n",
        name = spec.crate_name,
        lto = spec.lto,
        panic = spec.panic_mode,
    );
    fs::write(work_dir.join("Cargo.toml"), cargo_toml).map_err(|e| e.to_string())?;
    fs::write(work_dir.join("src/main.rs"), source_code).map_err(|e| e.to_string())?;

    let mut rustflags = String::new();
    if !spec.allow_unsafe {
        rustflags.push_str("-F unsafe-code");
    }
    if !spec.extra_rustflags.trim().is_empty() {
        if !rustflags.is_empty() {
            rustflags.push(' ');
        }
        rustflags.push_str(spec.extra_rustflags.trim());
    }

    let t0 = Instant::now();
    // Always use `cargo` (LLVM backend) for target-cpu=native / fat-LTO / PGO sweeps
    // so LLVM vectorization and PGO intrinsics are guaranteed active.
    let mut cmd = Command::new("cargo");
    cmd.current_dir(work_dir)
        .args(["build", "--release"])
        .env("CARGO_TARGET_DIR", shared_target)
        .env("RUSTFLAGS", &rustflags);
    strip_secret_env_vars(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("cargo spawn failed: {e}"))?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let diag = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        return Err(format!("cargo build failed:\n{}", diag.trim()));
    }
    let exe_name = if cfg!(windows) {
        format!("{}.exe", spec.crate_name)
    } else {
        spec.crate_name.to_string()
    };
    let bin_path = shared_target.join("release").join(exe_name);
    if !bin_path.exists() {
        return Err(format!("missing compiled binary at {}", bin_path.display()));
    }
    let bytes = fs::metadata(&bin_path).map_err(|e| e.to_string())?.len();
    let warnings = count_compiler_warnings(&diag);
    Ok((bin_path, bytes, compile_ms, warnings))
}

/// Executes the full Gate 2.5 recompilation & PGO sweep on a Rust champion source file,
/// re-verifying the immutable SHA-256 oracle after every compiler flag permutation.
pub fn run_gate25_sweep(cfg: &Gate25Config) -> Result<Gate25SweepReport, String> {
    let source_code = fs::read_to_string(&cfg.source_path).map_err(|e| {
        format!(
            "failed reading Gate 2.5 target {}: {e}",
            cfg.source_path.display()
        )
    })?;
    let allow_unsafe = cfg.security_profile.allow_unsafe_rust();

    // Gate 0 static contract validation before compiling anything
    let prop = CandidateProposal {
        id: "P1".into(),
        language: Language::Rust,
        backend: Backend::Llvm,
        strategy: "gate25_sweep".into(),
        hypothesis: "compiler flag and PGO sweep".into(),
        invariants: vec!["bit-exact SHA-256 across all compiler permutations".into()],
        source_code: source_code.clone(),
    };
    validate_candidate(&prop, allow_unsafe).map_err(|e| e.to_string())?;

    let _tc = ToolchainStatus::detect();
    let _forge = probe_forge();
    fs::create_dir_all(&cfg.workspace_dir).map_err(|e| e.to_string())?;
    let shared_target = cfg.workspace_dir.join(".shared_target");
    fs::create_dir_all(&shared_target).map_err(|e| e.to_string())?;
    let shared_target = fs::canonicalize(&shared_target).unwrap_or(shared_target);

    let corpus = Corpus::generate(&cfg.corpus);
    let profdata_bin = if cfg.enable_pgo {
        find_llvm_profdata()
    } else {
        None
    };

    // 1. Reference build (`default_release`) establishes the immutable SHA-256 oracle
    let ref_dir = cfg.workspace_dir.join("g25_default_release");
    let (ref_bin, ref_bytes, ref_compile_ms, ref_warns) = compile_rust_with_flags(
        &ref_dir,
        &shared_target,
        &source_code,
        &FlagBuildSpec {
            crate_name: "rf_g25_default",
            lto: "thin",
            panic_mode: "unwind",
            extra_rustflags: "",
            allow_unsafe,
        },
    )?;

    let oracle = BaselineOracle::establish_with_scale(
        &ref_bin,
        Some(&ref_dir),
        Language::Rust,
        ref_bytes,
        &corpus,
        cfg.warmup_runs,
        cfg.bench_runs.max(1),
        cfg.timeout_ms,
        cfg.bench_scale.max(1),
    )?;

    let mut variants = Vec::with_capacity(4);
    variants.push(Gate25VariantResult {
        profile_id: "default_release".into(),
        rustflags: if allow_unsafe {
            String::new()
        } else {
            "-F unsafe-code".into()
        },
        cargo_lto: "thin".into(),
        panic_mode: "unwind".into(),
        gate1_passed: true,
        skipped: false,
        compile_ms: ref_compile_ms,
        median_ms: Some(oracle.baseline_telemetry.median_ms),
        p95_ms: Some(oracle.baseline_telemetry.p95_ms),
        speedup_vs_default: Some(1.0),
        peak_rss_kb: Some(oracle.baseline_telemetry.hw.peak_rss_kb),
        binary_bytes: Some(ref_bytes),
        warning_count: ref_warns,
        score_delta: 0.0,
        output_sha256: Some(oracle.expected_sha256.clone()),
        notes: Some("baseline release reference".into()),
    });

    // 2. & 3. Safe CPU-native & Fat-LTO permutations
    let permutations = [
        (
            "target_cpu_native",
            "rf_g25_native",
            "thin",
            "unwind",
            "-C target-cpu=native",
            "host SIMD/ISA auto-vectorization",
        ),
        (
            "lto_fat_native",
            "rf_g25_fat_native",
            "fat",
            "abort",
            "-C target-cpu=native",
            "fat LTO + panic=abort + native ISA",
        ),
    ];

    for (pid, cname, lto, panic_m, extra_flags, note) in permutations {
        let dir = cfg.workspace_dir.join(format!("g25_{pid}"));
        let full_flags = if allow_unsafe {
            extra_flags.to_string()
        } else {
            format!("-F unsafe-code {extra_flags}")
        };
        match compile_rust_with_flags(
            &dir,
            &shared_target,
            &source_code,
            &FlagBuildSpec {
                crate_name: cname,
                lto,
                panic_mode: panic_m,
                extra_rustflags: extra_flags,
                allow_unsafe,
            },
        ) {
            Ok((bin, bytes, cms, warns)) => {
                let g1 =
                    oracle.verify_gate1_with_policy(&bin, &corpus, Language::Rust, !allow_unsafe);
                let rep = oracle.benchmark_gate2_with_quality(
                    &bin,
                    Some(&dir),
                    Language::Rust,
                    bytes,
                    &corpus,
                    cfg.warmup_runs,
                    cfg.bench_runs.max(1),
                    &cfg.weights,
                    g1,
                    Vec::new(),
                    warns,
                );
                let spd = rep.telemetry.as_ref().and_then(|t| {
                    if t.median_ms > 0.0 {
                        Some(oracle.baseline_telemetry.median_ms / t.median_ms)
                    } else {
                        None
                    }
                });
                variants.push(Gate25VariantResult {
                    profile_id: pid.into(),
                    rustflags: full_flags,
                    cargo_lto: lto.into(),
                    panic_mode: panic_m.into(),
                    gate1_passed: rep.gate1.passed,
                    skipped: false,
                    compile_ms: cms,
                    median_ms: rep.telemetry.as_ref().map(|t| t.median_ms),
                    p95_ms: rep.telemetry.as_ref().map(|t| t.p95_ms),
                    speedup_vs_default: spd,
                    peak_rss_kb: rep.telemetry.as_ref().map(|t| t.hw.peak_rss_kb),
                    binary_bytes: Some(bytes),
                    warning_count: warns,
                    score_delta: rep.score_delta,
                    output_sha256: Some(rep.gate1.output_sha256),
                    notes: rep.gate1.failure_reason.or_else(|| Some(note.into())),
                });
            }
            Err(err) => {
                variants.push(Gate25VariantResult {
                    profile_id: pid.into(),
                    rustflags: full_flags,
                    cargo_lto: lto.into(),
                    panic_mode: panic_m.into(),
                    gate1_passed: false,
                    skipped: false,
                    compile_ms: 0.0,
                    median_ms: None,
                    p95_ms: None,
                    speedup_vs_default: None,
                    peak_rss_kb: None,
                    binary_bytes: None,
                    warning_count: 0,
                    score_delta: -100.0,
                    output_sha256: None,
                    notes: Some(err.lines().next().unwrap_or("compile failed").into()),
                });
            }
        }
    }

    // 4. Optional 2-stage Profile-Guided Optimization (`pgo_native`) trained strictly on deterministic corpus
    if let Some(profdata) = &profdata_bin {
        let pgo_dir = cfg.workspace_dir.join("g25_pgo_native");
        let prof_raw_dir = pgo_dir.join("pgo_raw");
        let _ = fs::remove_dir_all(&prof_raw_dir);
        fs::create_dir_all(&prof_raw_dir).map_err(|e| e.to_string())?;
        let prof_raw_abs = fs::canonicalize(&prof_raw_dir).unwrap_or(prof_raw_dir);
        let merged_path = pgo_dir.join("merged.profdata");

        let gen_flags = format!(
            "-C target-cpu=native -C profile-generate={}",
            prof_raw_abs.display()
        );
        let pgo_res: Result<Gate25VariantResult, String> = (|| {
            let (inst_bin, _, gen_ms, _) = compile_rust_with_flags(
                &pgo_dir.join("stage1_gen"),
                &shared_target,
                &source_code,
                &FlagBuildSpec {
                    crate_name: "rf_g25_pgo_gen",
                    lto: "thin",
                    panic_mode: "abort",
                    extra_rustflags: &gen_flags,
                    allow_unsafe,
                },
            )?;
            // Train strictly on the deterministic corpus with env_clear() + LLVM_PROFILE_FILE
            // (cannot reuse read-only bwrap root because LLVM runtime must emit .profraw files).
            let train_wire = corpus.encode_wire();
            let prof_pattern = prof_raw_abs.join("pgo_%p_%m.profraw");
            let mut train_cmd = Command::new(&inst_bin);
            train_cmd
                .env_clear()
                .env("LC_ALL", "C")
                .env("LANG", "C")
                .env("TZ", "UTC")
                .env("LLVM_PROFILE_FILE", &prof_pattern)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            let mut child = train_cmd
                .spawn()
                .map_err(|e| format!("PGO training spawn failed: {e}"))?;
            if let Some(mut stdin) = child.stdin.take() {
                std::thread::spawn(move || {
                    use std::io::Write;
                    let _ = stdin.write_all(&train_wire);
                });
            }
            let st = child
                .wait()
                .map_err(|e| format!("PGO training wait failed: {e}"))?;
            if !st.success() {
                return Err(format!("PGO training binary exited with {st}"));
            }
            // Merge `.profraw` -> `merged.profdata`
            let mut merge_cmd = Command::new(profdata);
            merge_cmd
                .args(["merge", "-o"])
                .arg(&merged_path)
                .arg(&prof_raw_abs);
            strip_secret_env_vars(&mut merge_cmd);
            let merge_out = merge_cmd
                .output()
                .map_err(|e| format!("llvm-profdata merge failed: {e}"))?;
            if !merge_out.status.success() || !merged_path.exists() {
                return Err(format!(
                    "llvm-profdata merge error: {}",
                    String::from_utf8_lossy(&merge_out.stderr).trim()
                ));
            }
            let merged_abs = fs::canonicalize(&merged_path).unwrap_or(merged_path);
            let use_flags = format!(
                "-C target-cpu=native -C profile-use={} -C llvm-args=-pgo-warn-missing-function",
                merged_abs.display()
            );
            let (pgo_bin, bytes, use_ms, warns) = compile_rust_with_flags(
                &pgo_dir.join("stage2_use"),
                &shared_target,
                &source_code,
                &FlagBuildSpec {
                    crate_name: "rf_g25_pgo_use",
                    lto: "fat",
                    panic_mode: "abort",
                    extra_rustflags: &use_flags,
                    allow_unsafe,
                },
            )?;
            let g1 =
                oracle.verify_gate1_with_policy(&pgo_bin, &corpus, Language::Rust, !allow_unsafe);
            let rep = oracle.benchmark_gate2_with_quality(
                &pgo_bin,
                Some(&pgo_dir.join("stage2_use")),
                Language::Rust,
                bytes,
                &corpus,
                cfg.warmup_runs,
                cfg.bench_runs.max(1),
                &cfg.weights,
                g1,
                Vec::new(),
                warns,
            );
            let spd = rep.telemetry.as_ref().and_then(|t| {
                if t.median_ms > 0.0 {
                    Some(oracle.baseline_telemetry.median_ms / t.median_ms)
                } else {
                    None
                }
            });
            Ok(Gate25VariantResult {
                profile_id: "pgo_native".into(),
                rustflags: if allow_unsafe {
                    "-C target-cpu=native -C profile-use=merged.profdata".into()
                } else {
                    "-F unsafe-code -C target-cpu=native -C profile-use=merged.profdata".into()
                },
                cargo_lto: "fat".into(),
                panic_mode: "abort".into(),
                gate1_passed: rep.gate1.passed,
                skipped: false,
                compile_ms: gen_ms + use_ms,
                median_ms: rep.telemetry.as_ref().map(|t| t.median_ms),
                p95_ms: rep.telemetry.as_ref().map(|t| t.p95_ms),
                speedup_vs_default: spd,
                peak_rss_kb: rep.telemetry.as_ref().map(|t| t.hw.peak_rss_kb),
                binary_bytes: Some(bytes),
                warning_count: warns,
                score_delta: rep.score_delta,
                output_sha256: Some(rep.gate1.output_sha256),
                notes: rep
                    .gate1
                    .failure_reason
                    .or_else(|| Some("2-stage corpus-trained PGO + fat LTO".into())),
            })
        })();

        match pgo_res {
            Ok(v) => variants.push(v),
            Err(err) => variants.push(Gate25VariantResult {
                profile_id: "pgo_native".into(),
                rustflags: "-C target-cpu=native -C profile-use=...".into(),
                cargo_lto: "fat".into(),
                panic_mode: "abort".into(),
                gate1_passed: false,
                skipped: true,
                compile_ms: 0.0,
                median_ms: None,
                p95_ms: None,
                speedup_vs_default: None,
                peak_rss_kb: None,
                binary_bytes: None,
                warning_count: 0,
                score_delta: 0.0,
                output_sha256: None,
                notes: Some(format!(
                    "PGO skipped: {}",
                    err.lines().next().unwrap_or("runtime error")
                )),
            }),
        }
    } else {
        variants.push(Gate25VariantResult {
            profile_id: "pgo_native".into(),
            rustflags: "-C target-cpu=native -C profile-use=...".into(),
            cargo_lto: "fat".into(),
            panic_mode: "abort".into(),
            gate1_passed: false,
            skipped: true,
            compile_ms: 0.0,
            median_ms: None,
            p95_ms: None,
            speedup_vs_default: None,
            peak_rss_kb: None,
            binary_bytes: None,
            warning_count: 0,
            score_delta: 0.0,
            output_sha256: None,
            notes: Some("llvm-profdata not installed (rustup component add llvm-tools)".into()),
        });
    }

    let winner = variants
        .iter()
        .filter(|v| v.gate1_passed && !v.skipped)
        .max_by(|a, b| a.score_delta.total_cmp(&b.score_delta));

    Ok(Gate25SweepReport {
        target_name: cfg.target_name.clone(),
        security_profile: cfg.security_profile,
        corpus_profile: cfg.corpus.profile.as_str().into(),
        corpus_frames: corpus.frames.len(),
        bench_scale: cfg.bench_scale.max(1),
        oracle_sha256: oracle.expected_sha256,
        llvm_profdata_path: profdata_bin.map(|p| p.display().to_string()),
        winner_profile: winner.map(|w| w.profile_id.clone()),
        recommended_rustflags: winner.map(|w| w.rustflags.clone()),
        variants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate25_sweep_verifies_sha256_across_compiler_flag_permutations() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let src = root.join("examples/kernels/rust_baseline/src/main.rs");
        let tmp = std::env::temp_dir().join(format!("redforge_g25_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let report = run_gate25_sweep(&Gate25Config {
            target_name: "kv_hash_g25".into(),
            source_path: src,
            workspace_dir: tmp.clone(),
            security_profile: SecurityProfile::Strict,
            corpus: CorpusConfig {
                seed: 7,
                property_cases: 12,
                fuzz_cases: 12,
                max_payload_bytes: 256,
                custom_corpus_dir: None,
                profile: Default::default(),
            },
            warmup_runs: 0,
            bench_runs: 2,
            bench_scale: 1,
            timeout_ms: 15_000,
            weights: ScoreWeights::default(),
            enable_pgo: true,
        })
        .expect("Gate 2.5 sweep must succeed");

        assert!(report.variants.len() >= 3);
        let default_v = report
            .variants
            .iter()
            .find(|v| v.profile_id == "default_release")
            .unwrap();
        let native_v = report
            .variants
            .iter()
            .find(|v| v.profile_id == "target_cpu_native")
            .unwrap();
        let fat_v = report
            .variants
            .iter()
            .find(|v| v.profile_id == "lto_fat_native")
            .unwrap();
        assert!(default_v.gate1_passed);
        assert!(native_v.gate1_passed);
        assert!(fat_v.gate1_passed);
        assert_eq!(
            native_v.output_sha256.as_deref(),
            Some(report.oracle_sha256.as_str())
        );
        assert_eq!(
            fat_v.output_sha256.as_deref(),
            Some(report.oracle_sha256.as_str())
        );
        assert!(
            report
                .to_markdown()
                .contains("Gate 2.5 Recompilation & PGO Sweep")
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
