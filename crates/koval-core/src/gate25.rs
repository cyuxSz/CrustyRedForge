#![forbid(unsafe_code)]

//! Gate 2.5 — Automated Compiler Flag & Profile-Guided Optimization (PGO) Sweep (no raw assembly).
//!
//! Once a champion passes Gates 1 and 2, the same source is rebuilt with one option changed at a
//! time, so the report says what each one is worth against the default release build:
//! `target_cpu_native`, `lto_fat`, `panic_abort` and `pgo`, which trains on the search inputs and
//! is skipped without `llvm-profdata`. The options that win on their own are then built together
//! as `combined`. Every build must give the exact answers of the default one.

use crate::compiler::{compiler_command, count_compiler_warnings, long_path_hint, run_compiler};
use crate::contract::{Backend, CandidateProposal, Language, SecurityProfile, validate_candidate};
use crate::corpus::{Corpus, CorpusConfig};
use crate::duel::{
    Duel, DuelDetails, DuelGround, MIN_RUNS_FOR_P95, Verdict, proven_score, with_duel_memory,
};
use crate::oracle::{BaselineOracle, ScoreWeights, Telemetry};
use crate::sandbox::{RunPolicy, SandboxedRun, sandbox_status};
use crate::supervisor::{Limits, StdinSource, run_supervised};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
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
    /// Comparison in turns against the default build, on fresh inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duel: Option<Duel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<DuelDetails>,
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
    #[serde(default)]
    pub sandbox: String,
    pub variants: Vec<Gate25VariantResult>,
    pub winner_profile: Option<String>,
    pub recommended_rustflags: Option<String>,
}

impl Gate25SweepReport {
    /// Variants that did not produce a verified result, with the reason. Empty when every
    /// permutation compiled, ran and matched the oracle.
    pub fn failures(&self) -> Vec<String> {
        self.variants
            .iter()
            .filter(|v| v.skipped || !v.gate1_passed)
            .map(|v| {
                format!(
                    "{}: {}",
                    v.profile_id,
                    v.notes.as_deref().unwrap_or("failed without a reason")
                )
            })
            .collect()
    }

    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "## KOVAL Gate 2.5 Recompilation & PGO Sweep — `{}` (`{}` · `{}` · {} frames × {})\n\n",
            self.target_name,
            self.security_profile.as_str(),
            self.corpus_profile,
            self.corpus_frames,
            self.bench_scale
        ));
        md.push_str(&format!(
            "- **Oracle SHA-256:** `{}`\n- **llvm-profdata:** `{}`\n- **Sandbox:** `{}`\n",
            &self.oracle_sha256[..16.min(self.oracle_sha256.len())],
            self.llvm_profdata_path
                .as_deref()
                .unwrap_or("not installed (PGO skipped)"),
            self.sandbox
        ));
        if let Some(w) = &self.winner_profile {
            md.push_str(&format!("- **Winner Profile:** `{w}`\n"));
        }
        md.push('\n');
        md.push_str(
            "| Profile | LTO | Gate 1 | Median | Speedup [95%] | Peak RSS | Binary | Score | Notes |\n",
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
                .duel
                .as_ref()
                .map_or_else(|| "—".into(), |duel| format!("**{duel}**"));
            let rss = v
                .peak_rss_kb
                .map(|r| format!("{r} KB"))
                .unwrap_or_else(|| "unavailable".into());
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

fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = compiler_command(program);
    cmd.args(args);
    let out = run_compiler(cmd).ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The LLVM major version `rustc` was built with, from `rustc -vV`.
fn parse_llvm_major(version_text: &str) -> Option<u32> {
    let (_, rest) = version_text.split_once("LLVM version")?;
    rest.trim_start_matches([':', ' '])
        .split('.')
        .next()?
        .trim()
        .parse()
        .ok()
}

/// Locates an `llvm-profdata` that can read the profiles `rustc` writes. The raw profile format
/// changes between LLVM releases, so a system tool of another version rejects them. In order:
/// 1. the `llvm-tools` component of the active toolchain, which always matches;
/// 2. a system tool with the same LLVM major version;
/// 3. any other one, as a last resort: if it cannot read the profile the sweep reports it.
pub fn find_llvm_profdata() -> Option<PathBuf> {
    if let Some(sysroot) = command_stdout("rustc", &["--print", "sysroot"]) {
        let lib_dir = PathBuf::from(sysroot.trim()).join("lib").join("rustlib");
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

    let rustc_major = command_stdout("rustc", &["-vV"]).and_then(|v| parse_llvm_major(&v));
    let mut names = vec!["llvm-profdata".to_string()];
    if let Some(major) = rustc_major {
        names.insert(0, format!("llvm-profdata-{major}"));
    }
    let mut fallback = None;
    for name in names {
        if let Some(text) = command_stdout(&name, &["--version"]) {
            if rustc_major.is_some() && parse_llvm_major(&text) == rustc_major {
                return Some(PathBuf::from(name));
            }
            fallback.get_or_insert(PathBuf::from(name));
        }
    }
    fallback
}

/// Build options, all off in the default release build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BuildOptions {
    native: bool,
    fat_lto: bool,
    abort: bool,
    pgo: bool,
}

impl BuildOptions {
    fn lto(self) -> &'static str {
        if self.fat_lto { "fat" } else { "thin" }
    }

    fn panic_mode(self) -> &'static str {
        if self.abort { "abort" } else { "unwind" }
    }

    fn rustflags(self, allow_unsafe: bool) -> String {
        let mut flags = Vec::new();
        if !allow_unsafe {
            flags.push("-F unsafe-code");
        }
        if self.native {
            flags.push("-C target-cpu=native");
        }
        if self.pgo {
            flags.push("-C profile-use=merged.profdata");
        }
        flags.join(" ")
    }

    fn with(self, other: Self) -> Self {
        Self {
            native: self.native || other.native,
            fat_lto: self.fat_lto || other.fat_lto,
            abort: self.abort || other.abort,
            pgo: self.pgo || other.pgo,
        }
    }
}

const SINGLE_OPTIONS: [(&str, BuildOptions, &str); 4] = {
    let none = BuildOptions {
        native: false,
        fat_lto: false,
        abort: false,
        pgo: false,
    };
    [
        (
            "target_cpu_native",
            BuildOptions {
                native: true,
                ..none
            },
            "instructions of this processor only",
        ),
        (
            "lto_fat",
            BuildOptions {
                fat_lto: true,
                ..none
            },
            "whole-program link-time optimization",
        ),
        (
            "panic_abort",
            BuildOptions {
                abort: true,
                ..none
            },
            "no unwinding code",
        ),
        (
            "pgo",
            BuildOptions { pgo: true, ..none },
            "profile trained on the search inputs",
        ),
    ]
};

/// The options that won alone, together. One winner needs no second build.
fn combination(singles: &[(BuildOptions, f64)]) -> Option<BuildOptions> {
    let mut winners = singles.iter().filter(|(_, score)| *score > 0.0);
    let first = winners.next()?.0;
    let all = winners.fold(first, |all, (options, _)| all.with(*options));
    (all != first).then_some(all)
}

struct Built {
    binary: PathBuf,
    work_dir: PathBuf,
    bytes: u64,
    compile_ms: f64,
    warnings: u32,
}

struct FlagBuildSpec<'a> {
    crate_name: &'a str,
    lto: &'a str,
    panic_mode: &'a str,
    extra_rustflags: &'a str,
    allow_unsafe: bool,
}

/// The first letter of each word. The linker of Windows takes paths of up to 260 characters, and the
/// name of the crate is in them twice.
fn short_crate_name(id: &str) -> String {
    let initials: String = id.split('_').filter_map(|w| w.chars().next()).collect();
    format!("rf_g25_{initials}")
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
    let mut cmd = compiler_command("cargo");
    cmd.current_dir(work_dir)
        .args(["build", "--release"])
        .env("CARGO_TARGET_DIR", shared_target)
        .env("RUSTFLAGS", &rustflags);
    let out = run_compiler(cmd).map_err(|e| format!("cargo spawn failed: {e}"))?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let diag = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), out.stderr);
    if !out.status.success() {
        return Err(format!(
            "cargo build failed:\n{}{}",
            long_path_hint(&diag),
            diag.trim()
        ));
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
    let corpus = Corpus::for_search(&cfg.corpus)?;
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

    let _lock = crate::compiler::lock_workspace(&cfg.workspace_dir)?;
    let shared_target = cfg.workspace_dir.join(".shared_target");
    fs::create_dir_all(&shared_target).map_err(|e| e.to_string())?;
    let shared_target = fs::canonicalize(&shared_target).unwrap_or(shared_target);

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

    let sweep = Sweep {
        cfg,
        corpus: &corpus,
        oracle: &oracle,
        ground: prepare_ground(cfg, &ref_bin)?,
        source_code: &source_code,
        shared_target: &shared_target,
        profdata: profdata_bin.as_deref(),
        allow_unsafe,
    };

    let default_options = BuildOptions::default();
    let mut variants = vec![Gate25VariantResult {
        gate1_passed: true,
        compile_ms: ref_compile_ms,
        median_ms: Some(oracle.baseline_telemetry.median_ms),
        p95_ms: (cfg.bench_runs >= MIN_RUNS_FOR_P95).then_some(oracle.baseline_telemetry.p95_ms),
        speedup_vs_default: Some(1.0),
        peak_rss_kb: Some(oracle.baseline_telemetry.hw.peak_rss_kb).filter(|&rss| rss > 0),
        binary_bytes: Some(ref_bytes),
        warning_count: ref_warns,
        output_sha256: Some(oracle.expected_sha256.clone()),
        notes: Some("baseline release reference".into()),
        ..sweep.blank("default_release", default_options)
    }];
    let mut binaries = vec![ref_bin.clone()];
    let mut singles = Vec::new();
    for (id, options, note) in SINGLE_OPTIONS {
        if options.pgo && !cfg.enable_pgo {
            continue;
        }
        let (variant, binary) = sweep.try_options(id, options, note);
        singles.push((options, variant.score_delta));
        variants.push(variant);
        binaries.push(binary);
    }
    if let Some(options) = combination(&singles) {
        let (variant, binary) =
            sweep.try_options("combined", options, "every option that won alone");
        variants.push(variant);
        binaries.push(binary);
    }

    let winner = sweep.confirm_winner(&ref_bin, &mut variants, &binaries)?;
    let winner = &variants[winner];
    Ok(Gate25SweepReport {
        target_name: cfg.target_name.clone(),
        security_profile: cfg.security_profile,
        corpus_profile: cfg.corpus.profile.as_str().into(),
        corpus_frames: corpus.frames.len(),
        bench_scale: cfg.bench_scale.max(1),
        oracle_sha256: oracle.expected_sha256.clone(),
        sandbox: sandbox_status().label.into(),
        llvm_profdata_path: profdata_bin.as_ref().map(|p| p.display().to_string()),
        winner_profile: Some(winner.profile_id.clone()),
        recommended_rustflags: Some(winner.rustflags.clone()),
        variants,
    })
}

fn prepare_ground(cfg: &Gate25Config, reference: &Path) -> Result<DuelGround, String> {
    DuelGround::prepare_scaled(
        reference,
        Language::Rust,
        &cfg.corpus,
        cfg.bench_runs,
        cfg.timeout_ms,
        cfg.bench_scale,
    )
}

struct Sweep<'a> {
    cfg: &'a Gate25Config,
    corpus: &'a Corpus,
    oracle: &'a BaselineOracle,
    ground: DuelGround,
    source_code: &'a str,
    shared_target: &'a Path,
    profdata: Option<&'a Path>,
    allow_unsafe: bool,
}

impl Sweep<'_> {
    fn blank(&self, id: &str, options: BuildOptions) -> Gate25VariantResult {
        Gate25VariantResult {
            profile_id: id.into(),
            rustflags: options.rustflags(self.allow_unsafe),
            cargo_lto: options.lto().into(),
            panic_mode: options.panic_mode().into(),
            gate1_passed: false,
            skipped: false,
            compile_ms: 0.0,
            median_ms: None,
            p95_ms: None,
            speedup_vs_default: None,
            peak_rss_kb: None,
            binary_bytes: None,
            warning_count: 0,
            score_delta: 0.0,
            duel: None,
            details: None,
            output_sha256: None,
            notes: None,
        }
    }

    /// The result and the binary it came from, empty when there is none.
    fn try_options(
        &self,
        id: &str,
        options: BuildOptions,
        note: &str,
    ) -> (Gate25VariantResult, PathBuf) {
        let blank = self.blank(id, options);
        match self.build(id, options) {
            Ok(built) => {
                let result = self.measure(blank, &built, note);
                (result, built.binary)
            }
            Err(err) => {
                let reason = err.split_whitespace().collect::<Vec<_>>().join(" ");
                let failed = Gate25VariantResult {
                    skipped: options.pgo,
                    score_delta: if options.pgo { 0.0 } else { -100.0 },
                    notes: Some(if options.pgo {
                        format!("PGO skipped: {reason}")
                    } else {
                        reason
                    }),
                    ..blank
                };
                (failed, PathBuf::new())
            }
        }
    }

    fn compile(
        &self,
        id: &str,
        options: BuildOptions,
        dir: PathBuf,
        profile_flags: &str,
    ) -> Result<Built, String> {
        let native = if options.native {
            "-C target-cpu=native "
        } else {
            ""
        };
        let (binary, bytes, compile_ms, warnings) = compile_rust_with_flags(
            &dir,
            self.shared_target,
            self.source_code,
            &FlagBuildSpec {
                crate_name: &short_crate_name(id),
                lto: options.lto(),
                panic_mode: options.panic_mode(),
                extra_rustflags: &format!("{native}{profile_flags}"),
                allow_unsafe: self.allow_unsafe,
            },
        )?;
        Ok(Built {
            binary,
            work_dir: dir,
            bytes,
            compile_ms,
            warnings,
        })
    }

    fn build(&self, id: &str, options: BuildOptions) -> Result<Built, String> {
        let dir = self.cfg.workspace_dir.join(format!("g25_{id}"));
        if !options.pgo {
            return self.compile(id, options, dir, "");
        }
        let profdata = self
            .profdata
            .ok_or("llvm-profdata not installed (rustup component add llvm-tools)")?;
        let raw = dir.join("pgo_raw");
        let _ = fs::remove_dir_all(&raw);
        fs::create_dir_all(&raw).map_err(|e| e.to_string())?;
        let raw = fs::canonicalize(&raw).unwrap_or(raw);
        let merged = dir.join("merged.profdata");

        let trainer = self.compile(
            &format!("{id}_gen"),
            options,
            dir.join("stage1_gen"),
            &format!("-C profile-generate={}", raw.display()),
        )?;
        // Isolated like any other candidate run. The only thing opened for writing is the
        // directory the profiles land in.
        let train_cmd =
            SandboxedRun::new(&trainer.binary, self.cfg.timeout_ms, RunPolicy::default())
                .writable_dir(&raw)
                .env("LLVM_PROFILE_FILE", raw.join("pgo_%p_%m.profraw"))
                .into_command();
        let trained = run_supervised(
            train_cmd,
            StdinSource::Bytes(self.oracle.gate1_wire.clone()),
            false,
            &Limits::with_timeout(self.cfg.timeout_ms),
        )
        .map_err(|e| format!("PGO training run failed: {e}"))?;
        if !trained.status.success() {
            return Err(format!(
                "PGO training binary exited with {}",
                trained.status
            ));
        }
        let mut merge_cmd = compiler_command(profdata);
        merge_cmd.args(["merge", "-o"]).arg(&merged).arg(&raw);
        let merge =
            run_compiler(merge_cmd).map_err(|e| format!("llvm-profdata merge failed: {e}"))?;
        if !merge.status.success() || !merged.exists() {
            return Err(format!(
                "llvm-profdata merge error: {}",
                merge.stderr.trim()
            ));
        }
        let merged = fs::canonicalize(&merged).unwrap_or(merged);
        let built = self.compile(
            id,
            options,
            dir.join("stage2_use"),
            &format!(
                "-C profile-use={} -C llvm-args=-pgo-warn-missing-function",
                merged.display()
            ),
        )?;
        Ok(Built {
            compile_ms: trainer.compile_ms + built.compile_ms,
            ..built
        })
    }

    fn measure(
        &self,
        blank: Gate25VariantResult,
        built: &Built,
        note: &str,
    ) -> Gate25VariantResult {
        let strict = !self.allow_unsafe;
        let gate1 = self.oracle.verify_gate1_with_policy(
            &built.binary,
            self.corpus,
            Language::Rust,
            strict,
        );
        let mut report = self.oracle.benchmark_gate2_with_quality(
            &built.binary,
            Some(&built.work_dir),
            Language::Rust,
            built.bytes,
            self.corpus,
            self.cfg.warmup_runs,
            self.cfg.bench_runs.max(1),
            &self.cfg.weights,
            gate1,
            Vec::new(),
            built.warnings,
        );
        let settled = self.ground.settle_with_details(
            &mut report,
            &built.binary,
            &built.binary,
            Language::Rust,
            strict,
            &self.oracle.baseline_telemetry,
            &self.cfg.weights,
        );
        let (duel, details) = settled.unzip();
        let limit_broken = details.as_ref().and_then(|d| d.limit_broken.clone());
        let telemetry = report.telemetry.as_ref();
        Gate25VariantResult {
            gate1_passed: report.gate1.passed,
            compile_ms: built.compile_ms,
            median_ms: telemetry.map(|t| t.median_ms),
            p95_ms: telemetry
                .map(|t| t.p95_ms)
                .filter(|_| self.cfg.bench_runs >= MIN_RUNS_FOR_P95),
            speedup_vs_default: duel.as_ref().map(|d: &Duel| d.speedup.median),
            peak_rss_kb: telemetry.map(|t| t.hw.peak_rss_kb).filter(|&rss| rss > 0),
            binary_bytes: Some(built.bytes),
            warning_count: built.warnings,
            score_delta: report.score_delta,
            duel,
            details,
            output_sha256: Some(report.gate1.output_sha256),
            notes: report
                .gate1
                .failure_reason
                .or(limit_broken)
                .or_else(|| Some(note.into())),
            ..blank
        }
    }

    /// Index of the winner. The best of several may have been lucky, so it repeats its duel on
    /// other inputs; if the gain does not hold the next one gets the chance, and the default build
    /// wins when none does.
    fn confirm_winner(
        &self,
        reference: &Path,
        variants: &mut [Gate25VariantResult],
        binaries: &[PathBuf],
    ) -> Result<usize, String> {
        let mut order: Vec<usize> = (1..variants.len())
            .filter(|&i| variants[i].gate1_passed && variants[i].score_delta > 0.0)
            .collect();
        order.sort_by(|&a, &b| variants[b].score_delta.total_cmp(&variants[a].score_delta));
        if order.is_empty() {
            return Ok(0);
        }
        let ground = prepare_ground(self.cfg, reference)?;
        for i in order {
            let failure = match ground.duel_with_details(
                &binaries[i],
                &binaries[i],
                Language::Rust,
                !self.allow_unsafe,
            ) {
                Ok((duel, details)) => {
                    let baseline = &self.oracle.baseline_telemetry;
                    match not_repeated(baseline, &variants[i], &duel, &details, &self.cfg.weights) {
                        None => return Ok(i),
                        Some(reason) => reason,
                    }
                }
                Err(reason) => {
                    variants[i].gate1_passed = false;
                    reason
                }
            };
            variants[i].score_delta = variants[i].score_delta.min(0.0);
            variants[i].notes = Some(failure);
        }
        Ok(0)
    }
}

/// Why a second duel does not support a win, if it does not. Every limit counts again. With a
/// limit on time a slower program can still win, if its score does; without one it has to be as
/// fast again if speed was the reason, and not slower if it won by memory or size.
fn not_repeated(
    baseline: &Telemetry,
    variant: &Gate25VariantResult,
    again: &Duel,
    details: &DuelDetails,
    weights: &ScoreWeights,
) -> Option<String> {
    let mut candidate = baseline.clone();
    candidate.warning_count = variant.warning_count;
    candidate.hw.peak_rss_kb = variant.peak_rss_kb.unwrap_or(0);
    candidate.binary_bytes = variant.binary_bytes.unwrap_or(baseline.binary_bytes);
    let (base, cand) = with_duel_memory(baseline, &candidate, details, weights);
    if let Some(reason) = weights.limits.broken(&base, &cand, again) {
        return Some(format!("in a second duel {reason}"));
    }
    let was_faster = variant
        .duel
        .as_ref()
        .is_some_and(|first| first.verdict == Verdict::Faster);
    let holds = match weights.limits.slower {
        Some(_) => proven_score(&base, &cand, again, weights) > 0.0,
        None if was_faster => again.verdict == Verdict::Faster,
        None => again.verdict != Verdict::Slower,
    };
    (!holds).then(|| format!("the gain did not repeat in a second duel ({again})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_options_that_win_alone_are_combined() {
        let [native, lto, abort, pgo] = SINGLE_OPTIONS.map(|(_, options, _)| options);
        let both = combination(&[(native, 5.0), (lto, -1.0), (abort, 0.0), (pgo, 2.0)]).unwrap();
        assert!(both.native && both.pgo && !both.fat_lto && !both.abort);
        assert_eq!(combination(&[(native, 5.0), (lto, 0.0)]), None);
        assert_eq!(combination(&[(native, 0.0)]), None);
        assert_eq!(
            both.rustflags(false),
            "-F unsafe-code -C target-cpu=native -C profile-use=merged.profdata"
        );
    }

    #[test]
    fn a_second_duel_repeats_what_the_goal_asked_for() {
        use crate::duel::{Interval, Sides, Spread, verdict};
        use crate::goal::{Goal, Request};
        let mut baseline = Telemetry {
            min_ms: 100.0,
            median_ms: 100.0,
            p95_ms: 100.0,
            stddev_ms: 0.0,
            jitter_pct: 0.0,
            binary_bytes: 1000,
            warning_count: 0,
            rss_regression_warning: None,
            hw: Default::default(),
        };
        baseline.hw.peak_rss_kb = 10_000;
        let duel = |low, median, high| {
            let speedup = Interval { median, low, high };
            Duel {
                seed: 0,
                rounds: 9,
                verdict: verdict(&speedup),
                speedup,
                compute_speedup: None,
            }
        };
        let variant = Gate25VariantResult {
            profile_id: "x".into(),
            rustflags: String::new(),
            cargo_lto: String::new(),
            panic_mode: String::new(),
            gate1_passed: true,
            skipped: false,
            compile_ms: 0.0,
            median_ms: None,
            p95_ms: None,
            speedup_vs_default: None,
            peak_rss_kb: Some(6_000),
            binary_bytes: Some(1000),
            warning_count: 0,
            score_delta: 40.0,
            duel: Some(duel(1.1, 1.2, 1.3)),
            details: None,
            output_sha256: None,
            notes: None,
        };
        let holds = |goal, gain, kb: Option<u64>, again: Duel| {
            let weights = Request {
                goal,
                max_slower: Some(5.0),
                min_gain: gain,
                ..Default::default()
            }
            .weights()
            .unwrap();
            let details = DuelDetails {
                decided_by: String::new(),
                scale: 1,
                baseline_ms: 1.0,
                candidate_ms: 1.0,
                peak_memory_kb: kb.map(|kb| Sides {
                    baseline: Spread::of(vec![10_000; 3]).unwrap(),
                    candidate: Spread::of(vec![kb; 3]).unwrap(),
                }),
                held_out_examples: 0,
                heap_requests: None,
                limit_broken: None,
            };
            not_repeated(&baseline, &variant, &again, &details, &weights).is_none()
        };
        let slower = || duel(0.96, 0.965, 0.97);
        assert!(!holds(Goal::Speed, None, Some(10_000), slower()));
        assert!(holds(Goal::Speed, None, Some(10_000), duel(1.1, 1.2, 1.3)));
        assert!(holds(Goal::Memory, Some(30.0), Some(6_000), slower()));
        assert!(!holds(Goal::Memory, Some(30.0), Some(9_000), slower()));
        assert!(!holds(Goal::Memory, Some(30.0), None, slower()));
    }

    #[test]
    fn llvm_major_is_read_from_rustc_and_from_profdata() {
        let rustc = "rustc 1.101.0 (4fe83d837 2026-12-22)\nhost: x86_64-unknown-linux-gnu\nLLVM version: 23.1.8\n";
        let ubuntu = "Ubuntu LLVM version 18.1.3\n  Optimized build.\n";
        assert_eq!(parse_llvm_major(rustc), Some(23));
        assert_eq!(parse_llvm_major(ubuntu), Some(18));
        assert_eq!(parse_llvm_major("LLVM (http://llvm.org/)"), None);
    }

    #[test]
    fn gate25_sweep_verifies_sha256_across_compiler_flag_permutations() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let src = root.join("examples/kernels/rust_baseline/src/main.rs");
        let tmp = std::env::temp_dir().join(format!("koval_g25_unit_{}", std::process::id()));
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
        let names: std::collections::HashSet<_> = ["default_release", "pgo", "pgo_gen", "combined"]
            .into_iter()
            .chain([
                "combined_gen",
                "target_cpu_native",
                "lto_fat",
                "panic_abort",
            ])
            .map(short_crate_name)
            .collect();
        assert_eq!(names.len(), 8, "every build needs a name of its own");
        let failed: Vec<_> = report
            .variants
            .iter()
            .filter(|v| !v.gate1_passed && !v.skipped)
            .map(|v| (&v.profile_id, &v.notes))
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
        for id in [
            "default_release",
            "target_cpu_native",
            "lto_fat",
            "panic_abort",
        ] {
            let variant = report.variants.iter().find(|v| v.profile_id == id).unwrap();
            assert!(variant.gate1_passed, "{id}: {:?}", variant.notes);
            assert_eq!(
                variant.output_sha256.as_deref(),
                Some(report.oracle_sha256.as_str())
            );
        }
        let lto = &report.variants[2];
        assert_eq!(
            (lto.cargo_lto.as_str(), lto.panic_mode.as_str()),
            ("fat", "unwind")
        );
        assert!(!lto.rustflags.contains("native"), "one option at a time");
        let details = lto.details.as_ref().unwrap();
        assert!(details.baseline_ms > 0.0 && details.candidate_ms > 0.0);
        if cfg!(target_os = "linux") && Path::new("/usr/bin/time").is_file() {
            let memory = details.peak_memory_kb.as_ref().unwrap();
            assert!(memory.candidate.low > 0 && memory.candidate.low <= memory.candidate.high);
        }
        // With the toolchain's own `llvm-tools` there is no excuse for skipping PGO.
        if find_llvm_profdata().is_some_and(|p| p.is_absolute()) {
            assert_eq!(report.failures(), Vec::<String>::new());
            assert!(report.variants.iter().any(|v| v.profile_id == "pgo"));
        }
        assert!(
            report
                .to_markdown()
                .contains("Gate 2.5 Recompilation & PGO Sweep")
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
