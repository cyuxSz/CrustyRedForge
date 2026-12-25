#![forbid(unsafe_code)]

use crate::contract::Language;
use crate::corpus::{
    Corpus, decode_frame_slices, decode_frames, encode_frames, shrink_failing_input,
};
use crate::profiler::{
    HardwareProfile, TempInputFile, collect_hardware_profile, collect_hardware_profile_with_file,
    kill_process_by_pid,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreWeights {
    pub latency: f64,
    pub memory: f64,
    pub cpu_cycles: f64,
    pub binary_size: f64,
}

impl Default for ScoreWeights {
    fn default() -> Self {
        Self {
            latency: 45.0,
            memory: 35.0,
            cpu_cycles: 10.0,
            binary_size: 10.0,
        }
    }
}

/// Verification mode for Gate 1 oracle equivalence checks.
/// - `BitExactSha256` (strict default): zero bit divergence allowed (required for integer quantization,
///   BitNet 1.58-bit `I2_S`, bit-unpacking, and MoE Top-K routing indices).
/// - `BoundedFloatTolerance`: used exclusively for final `f16`/`bf16`/`f32` accumulation stages where
///   associative floating-point reordering occurs, enforcing strict NaN/Inf parity plus worst-case
///   absolute, relative, and ULP bounds.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum OracleMode {
    #[default]
    BitExactSha256,
    BoundedFloatTolerance {
        max_rel_err: f32,
        max_abs_err: f32,
    },
}

/// Worst-case numerical error telemetry captured under `OracleMode::BoundedFloatTolerance`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FloatToleranceTelemetry {
    pub max_abs_err: f32,
    pub max_rel_err: f32,
    pub max_ulp_diff: u32,
    pub elements_checked: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate1Result {
    pub passed: bool,
    pub output_sha256: String,
    pub frames_checked: usize,
    pub failure_reason: Option<String>,
    pub shrunk_counterexample_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_telemetry: Option<FloatToleranceTelemetry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Telemetry {
    pub min_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub stddev_ms: f64,
    #[serde(default)]
    pub jitter_pct: f64,
    pub binary_bytes: u64,
    #[serde(default)]
    pub warning_count: u32,
    #[serde(default)]
    pub rss_regression_warning: Option<String>,
    pub hw: HardwareProfile,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub gate1: Gate1Result,
    pub telemetry: Option<Telemetry>,
    pub score_delta: f64,
}

pub struct BaselineOracle {
    pub binary_path: std::path::PathBuf,
    pub expected_raw: Vec<u8>,
    pub expected_frames: Vec<Vec<u8>>,
    pub expected_sha256: String,
    pub baseline_telemetry: Telemetry,
    pub timeout_ms: u64,
    /// Optional Gate 2 repetition multiplier (>1 scales stream work above `execve` startup noise).
    pub bench_scale: usize,
    gate1_wire: Vec<u8>,
    bench_wire: Vec<u8>,
    expected_bench_sha256: String,
    expected_bench_raw: Option<Vec<u8>>,
    shared_gate1_in: Option<TempInputFile>,
    shared_bench_in: Option<TempInputFile>,
}

pub struct RunCapture {
    pub stdout: Vec<u8>,
    pub stderr: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
enum LinuxSandbox {
    BwrapAndPrlimit { bwrap: PathBuf, prlimit: PathBuf },
    PrlimitOnly { prlimit: PathBuf },
    BwrapOnly { bwrap: PathBuf },
    None,
}

fn resolve_exe_path(name: &str) -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let fallback = PathBuf::from(format!("/usr/bin/{name}"));
    fallback.is_file().then_some(fallback)
}

fn detect_linux_sandbox() -> &'static LinuxSandbox {
    static SANDBOX: OnceLock<LinuxSandbox> = OnceLock::new();
    SANDBOX.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            return LinuxSandbox::None;
        }
        let prlimit_path = resolve_exe_path("prlimit").filter(|p| {
            Command::new(p)
                .args(["--cpu=5", "--", "/bin/true"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        });
        let bwrap_path = resolve_exe_path("bwrap").filter(|p| {
            Command::new(p)
                .args([
                    "--ro-bind",
                    "/",
                    "/",
                    "--dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "--unshare-net",
                    "--clearenv",
                    "--die-with-parent",
                    "--",
                    "/bin/true",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        });

        match (bwrap_path, prlimit_path) {
            (Some(bwrap), Some(prlimit)) => LinuxSandbox::BwrapAndPrlimit { bwrap, prlimit },
            (None, Some(prlimit)) => LinuxSandbox::PrlimitOnly { prlimit },
            (Some(bwrap), None) => LinuxSandbox::BwrapOnly { bwrap },
            (None, None) => LinuxSandbox::None,
        }
    })
}

/// Execution policy for untrusted candidate binaries.
#[derive(Debug, Clone, Copy, Default)]
pub struct RunPolicy {
    /// Disable `RLIMIT_AS` virtual address space cap (required for ASan shadow memory, Zig, Rattle).
    /// CPU time limit (`--cpu`), network isolation (`--unshare-net`), env isolation (`env_clear`),
    /// and Gate 1.5 Peak RSS anti-DoS remain active.
    pub disable_as_limit: bool,
    /// Set strict halt-on-error options for Clang/GCC ASan + UBSan binaries.
    pub asan_mode: bool,
}

impl RunPolicy {
    pub fn for_gate1(language: Language, strict: bool) -> Self {
        let disable_as_limit =
            crate::adapters::adapter_for(language).needs_relaxed_as_limit(strict);
        let asan_mode = strict && matches!(language, Language::C | Language::Cpp);
        Self {
            disable_as_limit,
            asan_mode,
        }
    }

    pub fn for_gate2(language: Language) -> Self {
        let disable_as_limit = crate::adapters::adapter_for(language).needs_relaxed_as_limit(false);
        Self {
            disable_as_limit,
            asan_mode: false,
        }
    }
}

/// Applies strict environment isolation so untrusted candidate binaries NEVER inherit host secrets
/// (`REDFORGE_API_KEY`, `GH_TOKEN`, cloud credentials, `HOME`, etc.).
pub(crate) fn apply_isolated_candidate_env(cmd: &mut Command, asan_mode: bool) {
    cmd.env_clear()
        .env("LC_ALL", "C")
        .env("LANG", "C")
        .env("TZ", "UTC");
    #[cfg(windows)]
    if let Some(sys_root) = std::env::var_os("SYSTEMROOT") {
        cmd.env("SYSTEMROOT", sys_root);
    }
    if asan_mode {
        cmd.env(
            "ASAN_OPTIONS",
            "detect_leaks=0:halt_on_error=1:abort_on_error=0",
        )
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1");
    }
}

fn build_sandboxed_command_with_policy(
    binary: &Path,
    timeout_ms: u64,
    policy: RunPolicy,
) -> Command {
    let cpu_secs = (timeout_ms.div_ceil(1000)).max(2);
    // 2 GiB virtual address space cap for standard Rust/Blood binaries; bypassed for ASan/Zig/Rattle.
    let as_bytes: u64 = 2 * 1024 * 1024 * 1024;
    let mut cmd = match detect_linux_sandbox() {
        LinuxSandbox::BwrapAndPrlimit { bwrap, prlimit } => {
            let mut cmd = Command::new(bwrap);
            cmd.args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--clearenv",
                "--setenv",
                "LC_ALL",
                "C",
                "--setenv",
                "LANG",
                "C",
                "--setenv",
                "TZ",
                "UTC",
                "--die-with-parent",
            ]);
            if policy.asan_mode {
                cmd.args([
                    "--setenv",
                    "ASAN_OPTIONS",
                    "detect_leaks=0:halt_on_error=1:abort_on_error=0",
                    "--setenv",
                    "UBSAN_OPTIONS",
                    "halt_on_error=1:print_stacktrace=1",
                ]);
            }
            cmd.arg("--").arg(prlimit);
            if !policy.disable_as_limit {
                cmd.arg(format!("--as={as_bytes}"));
            }
            cmd.args([&format!("--cpu={cpu_secs}"), "--"]).arg(binary);
            cmd
        }
        LinuxSandbox::PrlimitOnly { prlimit } => {
            let mut cmd = Command::new(prlimit);
            if !policy.disable_as_limit {
                cmd.arg(format!("--as={as_bytes}"));
            }
            cmd.args([&format!("--cpu={cpu_secs}"), "--"]).arg(binary);
            cmd
        }
        LinuxSandbox::BwrapOnly { bwrap } => {
            let mut cmd = Command::new(bwrap);
            cmd.args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--clearenv",
                "--setenv",
                "LC_ALL",
                "C",
                "--setenv",
                "LANG",
                "C",
                "--setenv",
                "TZ",
                "UTC",
                "--die-with-parent",
            ]);
            if policy.asan_mode {
                cmd.args([
                    "--setenv",
                    "ASAN_OPTIONS",
                    "detect_leaks=0:halt_on_error=1:abort_on_error=0",
                    "--setenv",
                    "UBSAN_OPTIONS",
                    "halt_on_error=1:print_stacktrace=1",
                ]);
            }
            cmd.arg("--").arg(binary);
            cmd
        }
        LinuxSandbox::None => Command::new(binary),
    };
    apply_isolated_candidate_env(&mut cmd, policy.asan_mode);
    cmd
}

/// Repeats a framed wire stream `scale` times so Gate 2 measurements exceed process startup noise.
pub fn scale_wire_stream(wire: &[u8], scale: usize) -> Vec<u8> {
    let n = scale.max(1);
    if n == 1 {
        return wire.to_vec();
    }
    let mut out = Vec::with_capacity(wire.len().saturating_mul(n));
    for _ in 0..n {
        out.extend_from_slice(wire);
    }
    out
}

/// Runs a binary with zero-polling `child.wait()` timing and a separate Condvar watchdog thread
/// that kills hung/infinite-loop candidates if they exceed `timeout_ms`.
pub fn run_binary_once(
    binary: &Path,
    wire_input: &[u8],
    timeout_ms: u64,
) -> Result<RunCapture, String> {
    run_binary_once_with_policy(binary, wire_input, timeout_ms, RunPolicy::default())
}

pub fn run_binary_once_with_policy(
    binary: &Path,
    wire_input: &[u8],
    timeout_ms: u64,
    policy: RunPolicy,
) -> Result<RunCapture, String> {
    let t0 = Instant::now();
    let mut cmd = build_sandboxed_command_with_policy(binary, timeout_ms, policy);
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", binary.display()))?;

    let pid = child.id();

    let stdin_data = wire_input.to_vec();
    let mut stdin_pipe = child.stdin.take();
    let writer_handle = thread::spawn(move || {
        if let Some(mut s) = stdin_pipe.take() {
            let _ = s.write_all(&stdin_data);
        }
    });

    let mut stdout_pipe = child.stdout.take();
    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe.take() {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let mut stderr_pipe = child.stderr.take();
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe.take() {
            let _ = r.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });

    let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
    let timed_out = Arc::new(AtomicBool::new(false));
    let deadline = Duration::from_millis(timeout_ms.max(250));

    let wd_done = Arc::clone(&done_pair);
    let wd_timed_out = Arc::clone(&timed_out);
    let watchdog = thread::spawn(move || {
        let (lock, cvar) = &*wd_done;
        let Ok(guard) = lock.lock() else {
            return;
        };
        let (finished, _) = cvar
            .wait_timeout_while(guard, deadline, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        if !*finished {
            wd_timed_out.store(true, Ordering::SeqCst);
            kill_process_by_pid(pid);
        }
    });

    let status = child.wait().map_err(|e| format!("wait error: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    {
        let (lock, cvar) = &*done_pair;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_all();
        }
    }
    let _ = watchdog.join();
    let _ = writer_handle.join();
    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    if timed_out.load(Ordering::SeqCst) {
        return Err(format!("timeout exceeded ({timeout_ms} ms) — killed"));
    }

    if !status.success() {
        return Err(format!("non-zero exit ({:?}): {}", status.code(), stderr));
    }

    Ok(RunCapture {
        stdout,
        stderr,
        elapsed_ms,
    })
}

/// Runs a binary reading stdin directly from an existing `TempInputFile` (zero per-iteration clones
/// or writer threads) with zero-polling `child.wait()` timing and a Condvar watchdog thread.
fn run_binary_once_from_file_with_policy(
    binary: &Path,
    stdin_file: &TempInputFile,
    timeout_ms: u64,
    policy: RunPolicy,
) -> Result<RunCapture, String> {
    let stdin_stdio = stdin_file
        .open_stdio()
        .ok_or_else(|| "failed opening shared stdin temp file".to_string())?;
    let t0 = Instant::now();
    let mut cmd = build_sandboxed_command_with_policy(binary, timeout_ms, policy);
    let mut child = cmd
        .stdin(stdin_stdio)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", binary.display()))?;

    let pid = child.id();

    let mut stdout_pipe = child.stdout.take();
    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe.take() {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let mut stderr_pipe = child.stderr.take();
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe.take() {
            let _ = r.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });

    let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
    let timed_out = Arc::new(AtomicBool::new(false));
    let deadline = Duration::from_millis(timeout_ms.max(250));

    let wd_done = Arc::clone(&done_pair);
    let wd_timed_out = Arc::clone(&timed_out);
    let watchdog = thread::spawn(move || {
        let (lock, cvar) = &*wd_done;
        let Ok(guard) = lock.lock() else {
            return;
        };
        let (finished, _) = cvar
            .wait_timeout_while(guard, deadline, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        if !*finished {
            wd_timed_out.store(true, Ordering::SeqCst);
            kill_process_by_pid(pid);
        }
    });

    let status = child.wait().map_err(|e| format!("wait error: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    {
        let (lock, cvar) = &*done_pair;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_all();
        }
    }
    let _ = watchdog.join();
    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    if timed_out.load(Ordering::SeqCst) {
        return Err(format!("timeout exceeded ({timeout_ms} ms) — killed"));
    }

    if !status.success() {
        return Err(format!("non-zero exit ({:?}): {}", status.code(), stderr));
    }

    Ok(RunCapture {
        stdout,
        stderr,
        elapsed_ms,
    })
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

#[allow(clippy::too_many_arguments)]
pub fn benchmark_binary(
    binary: &Path,
    work_dir: Option<&Path>,
    language: Language,
    wire_input: &[u8],
    binary_bytes: u64,
    warmup: usize,
    iterations: usize,
    timeout_ms: u64,
    budget_warnings: Vec<String>,
) -> Result<(Vec<u8>, Telemetry), String> {
    let owned_in = TempInputFile::create(wire_input);
    benchmark_binary_with_file(
        binary,
        work_dir,
        language,
        wire_input,
        owned_in.as_ref(),
        binary_bytes,
        warmup,
        iterations,
        timeout_ms,
        budget_warnings,
    )
}

#[allow(clippy::too_many_arguments)]
fn benchmark_binary_with_file(
    binary: &Path,
    work_dir: Option<&Path>,
    language: Language,
    wire_input: &[u8],
    shared_in: Option<&TempInputFile>,
    binary_bytes: u64,
    warmup: usize,
    iterations: usize,
    timeout_ms: u64,
    budget_warnings: Vec<String>,
) -> Result<(Vec<u8>, Telemetry), String> {
    let policy = RunPolicy::for_gate2(language);
    let run_once = || match shared_in {
        Some(tf) => run_binary_once_from_file_with_policy(binary, tf, timeout_ms, policy),
        None => run_binary_once_with_policy(binary, wire_input, timeout_ms, policy),
    };

    let mut last_out = Vec::new();
    let mut last_stderr = String::new();

    for _ in 0..warmup {
        let cap = run_once()?;
        last_out = cap.stdout;
        last_stderr = cap.stderr;
    }

    let mut samples = Vec::with_capacity(iterations.max(1));
    for _ in 0..iterations.max(1) {
        let cap = run_once()?;
        if !last_out.is_empty() && cap.stdout != last_out {
            return Err("non-deterministic output detected across repeated runs!".into());
        }
        last_out = cap.stdout;
        last_stderr = cap.stderr;
        samples.push(cap.elapsed_ms);
    }

    samples.sort_by(|a, b| a.total_cmp(b));
    let min_ms = samples[0];
    let median_ms = samples[samples.len() / 2];
    let p95_idx = ((samples.len() as f64 * 0.95).floor() as usize).min(samples.len() - 1);
    let p95_ms = samples[p95_idx];
    let mean = samples.iter().sum::<f64>() / (samples.len() as f64);
    let variance = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (samples.len() as f64);
    let stddev_ms = variance.sqrt();
    let jitter_pct = if median_ms > 0.0 {
        ((stddev_ms / median_ms) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    let hw = match shared_in {
        Some(tf) => collect_hardware_profile_with_file(
            binary,
            work_dir,
            language,
            tf,
            &last_stderr,
            budget_warnings,
            timeout_ms,
        ),
        None => collect_hardware_profile(
            binary,
            work_dir,
            language,
            wire_input,
            &last_stderr,
            budget_warnings,
            timeout_ms,
        ),
    };

    Ok((
        last_out,
        Telemetry {
            min_ms,
            median_ms,
            p95_ms,
            stddev_ms,
            jitter_pct,
            binary_bytes,
            warning_count: 0,
            rss_regression_warning: None,
            hw,
        },
    ))
}

impl BaselineOracle {
    #[allow(clippy::too_many_arguments)]
    pub fn establish(
        binary_path: &Path,
        work_dir: Option<&Path>,
        language: Language,
        binary_bytes: u64,
        corpus: &Corpus,
        warmup: usize,
        iterations: usize,
        timeout_ms: u64,
    ) -> Result<Self, String> {
        Self::establish_with_scale(
            binary_path,
            work_dir,
            language,
            binary_bytes,
            corpus,
            warmup,
            iterations,
            timeout_ms,
            1,
        )
    }

    /// Establishes the baseline oracle with an optional Gate 2 scaling factor (`bench_scale >= 1`)
    /// so Gate 1 runs on the exact corpus while Gate 2 benchmarks a repeated stream to overcome
    /// `execve` startup noise. Pre-encodes wires and caches shared `TempInputFile`s once for the
    /// entire multi-generation session.
    #[allow(clippy::too_many_arguments)]
    pub fn establish_with_scale(
        binary_path: &Path,
        work_dir: Option<&Path>,
        language: Language,
        binary_bytes: u64,
        corpus: &Corpus,
        warmup: usize,
        iterations: usize,
        timeout_ms: u64,
        bench_scale: usize,
    ) -> Result<Self, String> {
        let scale = bench_scale.max(1);
        let gate1_wire = corpus.encode_wire();
        let shared_gate1_in = TempInputFile::create(&gate1_wire);

        let base_policy = RunPolicy::for_gate2(language);
        let expected_raw = if scale == 1 {
            None
        } else {
            let cap = match &shared_gate1_in {
                Some(tf) => {
                    run_binary_once_from_file_with_policy(binary_path, tf, timeout_ms, base_policy)?
                }
                None => {
                    run_binary_once_with_policy(binary_path, &gate1_wire, timeout_ms, base_policy)?
                }
            };
            Some(cap.stdout)
        };

        let bench_wire = scale_wire_stream(&gate1_wire, scale);
        let shared_bench_in = if scale == 1 {
            None
        } else {
            TempInputFile::create(&bench_wire)
        };
        let bench_tf = if scale == 1 {
            shared_gate1_in.as_ref()
        } else {
            shared_bench_in.as_ref()
        };

        let (bench_raw, baseline_telemetry) = benchmark_binary_with_file(
            binary_path,
            work_dir,
            language,
            &bench_wire,
            bench_tf,
            binary_bytes,
            warmup,
            iterations,
            timeout_ms,
            Vec::new(),
        )?;

        let expected_bench_sha256 = sha256_hex(&bench_raw);
        let (expected_raw, expected_bench_raw) = match expected_raw {
            Some(g1) => (g1, Some(bench_raw)),
            None => (bench_raw, None),
        };
        let expected_frames = decode_frames(&expected_raw)?;
        if expected_frames.len() != corpus.frames.len() {
            return Err(format!(
                "baseline frame count mismatch: expected {}, got {}",
                corpus.frames.len(),
                expected_frames.len()
            ));
        }
        let expected_sha256 = sha256_hex(&expected_raw);

        Ok(Self {
            binary_path: binary_path.to_path_buf(),
            expected_raw,
            expected_frames,
            expected_sha256,
            baseline_telemetry,
            timeout_ms,
            bench_scale: scale,
            gate1_wire,
            bench_wire,
            expected_bench_sha256,
            expected_bench_raw,
            shared_gate1_in,
            shared_bench_in,
        })
    }

    /// Gate 1 only (can run concurrently across candidates, reusing cached wire & temp file).
    pub fn verify_gate1(&self, candidate_bin: &Path, corpus: &Corpus) -> Gate1Result {
        self.verify_gate1_with_policy(candidate_bin, corpus, Language::Rust, true)
    }

    /// Gate 1 with language-aware sandbox & sanitizer policy (ASan+UBSan for C/C++, ReleaseSafe for Zig).
    pub fn verify_gate1_with_policy(
        &self,
        candidate_bin: &Path,
        corpus: &Corpus,
        language: Language,
        strict: bool,
    ) -> Gate1Result {
        self.verify_gate1_with_mode(
            candidate_bin,
            corpus,
            language,
            strict,
            OracleMode::BitExactSha256,
        )
    }

    /// Dual-mode Gate 1 verifier supporting strict `OracleMode::BitExactSha256` (default) and
    /// `OracleMode::BoundedFloatTolerance` for final floating-point tensor accumulation stages.
    pub fn verify_gate1_with_mode(
        &self,
        candidate_bin: &Path,
        corpus: &Corpus,
        language: Language,
        strict: bool,
        mode: OracleMode,
    ) -> Gate1Result {
        let policy = RunPolicy::for_gate1(language, strict);
        let cap = match &self.shared_gate1_in {
            Some(tf) => {
                run_binary_once_from_file_with_policy(candidate_bin, tf, self.timeout_ms, policy)
            }
            None => run_binary_once_with_policy(
                candidate_bin,
                &self.gate1_wire,
                self.timeout_ms,
                policy,
            ),
        };
        let cap = match cap {
            Ok(c) => c,
            Err(err) => {
                return Gate1Result {
                    passed: false,
                    output_sha256: String::new(),
                    frames_checked: 0,
                    failure_reason: Some(err),
                    shrunk_counterexample_hex: None,
                    float_telemetry: None,
                };
            }
        };

        let actual_sha = sha256_hex(&cap.stdout);
        match mode {
            OracleMode::BitExactSha256 => {
                if cap.stdout != self.expected_raw {
                    let shrunk = self.find_and_shrink_mismatch(candidate_bin, corpus, &cap.stdout);
                    return Gate1Result {
                        passed: false,
                        output_sha256: actual_sha.clone(),
                        frames_checked: corpus.frames.len(),
                        failure_reason: Some(format!(
                            "bit-for-bit divergence (expected {}, got {})",
                            &self.expected_sha256[..12],
                            &actual_sha[..12]
                        )),
                        shrunk_counterexample_hex: shrunk.map(hex::encode),
                        float_telemetry: None,
                    };
                }
                Gate1Result {
                    passed: true,
                    output_sha256: actual_sha,
                    frames_checked: corpus.frames.len(),
                    failure_reason: None,
                    shrunk_counterexample_hex: None,
                    float_telemetry: None,
                }
            }
            OracleMode::BoundedFloatTolerance {
                max_rel_err,
                max_abs_err,
            } => match verify_f32_stream_tolerance(
                &self.expected_raw,
                &cap.stdout,
                max_rel_err,
                max_abs_err,
            ) {
                Ok(ft) => Gate1Result {
                    passed: true,
                    output_sha256: actual_sha,
                    frames_checked: corpus.frames.len(),
                    failure_reason: None,
                    shrunk_counterexample_hex: None,
                    float_telemetry: Some(ft),
                },
                Err(reason) => {
                    let shrunk = self.find_and_shrink_mismatch(candidate_bin, corpus, &cap.stdout);
                    Gate1Result {
                        passed: false,
                        output_sha256: actual_sha,
                        frames_checked: corpus.frames.len(),
                        failure_reason: Some(reason),
                        shrunk_counterexample_hex: shrunk.map(hex::encode),
                        float_telemetry: None,
                    }
                }
            },
        }
    }

    /// Gate 2 only (MUST run sequentially so hardware counters & latency do not contend).
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_gate2(
        &self,
        candidate_bin: &Path,
        work_dir: Option<&Path>,
        language: Language,
        binary_bytes: u64,
        corpus: &Corpus,
        warmup: usize,
        iterations: usize,
        weights: &ScoreWeights,
        gate1: Gate1Result,
        budget_warnings: Vec<String>,
    ) -> EvalReport {
        self.benchmark_gate2_with_quality(
            candidate_bin,
            work_dir,
            language,
            binary_bytes,
            corpus,
            warmup,
            iterations,
            weights,
            gate1,
            budget_warnings,
            0,
        )
    }

    /// Gate 2 with Gate 1.5 quality & anti-DoS scoring (compiler warning penalty + >2.5x Peak RSS guard).
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_gate2_with_quality(
        &self,
        candidate_bin: &Path,
        work_dir: Option<&Path>,
        language: Language,
        binary_bytes: u64,
        corpus: &Corpus,
        warmup: usize,
        iterations: usize,
        weights: &ScoreWeights,
        gate1: Gate1Result,
        budget_warnings: Vec<String>,
        warning_count: u32,
    ) -> EvalReport {
        self.benchmark_gate2_with_mode(
            candidate_bin,
            work_dir,
            language,
            binary_bytes,
            corpus,
            warmup,
            iterations,
            weights,
            gate1,
            budget_warnings,
            warning_count,
            OracleMode::BitExactSha256,
        )
    }

    /// Gate 2 with explicit `OracleMode` verification on the optimized Gate 2 binary.
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_gate2_with_mode(
        &self,
        candidate_bin: &Path,
        work_dir: Option<&Path>,
        language: Language,
        binary_bytes: u64,
        corpus: &Corpus,
        warmup: usize,
        iterations: usize,
        weights: &ScoreWeights,
        mut gate1: Gate1Result,
        budget_warnings: Vec<String>,
        warning_count: u32,
        mode: OracleMode,
    ) -> EvalReport {
        if !gate1.passed {
            return EvalReport {
                gate1,
                telemetry: None,
                score_delta: -100.0,
            };
        }

        let bench_tf = if self.bench_scale == 1 {
            self.shared_gate1_in.as_ref()
        } else {
            self.shared_bench_in.as_ref()
        };

        match benchmark_binary_with_file(
            candidate_bin,
            work_dir,
            language,
            &self.bench_wire,
            bench_tf,
            binary_bytes,
            warmup,
            iterations,
            self.timeout_ms,
            budget_warnings,
        ) {
            Ok((bench_out, mut telemetry)) => {
                match mode {
                    OracleMode::BitExactSha256 => {
                        if sha256_hex(&bench_out) != self.expected_bench_sha256 {
                            return EvalReport {
                                gate1: Gate1Result {
                                    passed: false,
                                    output_sha256: sha256_hex(&bench_out),
                                    frames_checked: corpus.frames.len(),
                                    failure_reason: Some(
                                        "non-deterministic output during benchmark".into(),
                                    ),
                                    shrunk_counterexample_hex: None,
                                    float_telemetry: None,
                                },
                                telemetry: None,
                                score_delta: -100.0,
                            };
                        }
                    }
                    OracleMode::BoundedFloatTolerance {
                        max_rel_err,
                        max_abs_err,
                    } => {
                        let exp_ref = self
                            .expected_bench_raw
                            .as_deref()
                            .unwrap_or(&self.expected_raw);
                        match verify_f32_stream_tolerance(
                            exp_ref,
                            &bench_out,
                            max_rel_err,
                            max_abs_err,
                        ) {
                            Ok(ft) => {
                                gate1.float_telemetry = Some(ft);
                            }
                            Err(reason) => {
                                return EvalReport {
                                    gate1: Gate1Result {
                                        passed: false,
                                        output_sha256: sha256_hex(&bench_out),
                                        frames_checked: corpus.frames.len(),
                                        failure_reason: Some(format!(
                                            "Gate 2 float tolerance failure: {reason}"
                                        )),
                                        shrunk_counterexample_hex: None,
                                        float_telemetry: None,
                                    },
                                    telemetry: None,
                                    score_delta: -100.0,
                                };
                            }
                        }
                    }
                }
                telemetry.warning_count = warning_count;
                let base_rss = self.baseline_telemetry.hw.peak_rss_kb;
                let cand_rss = telemetry.hw.peak_rss_kb;
                if base_rss > 0 && cand_rss > base_rss.saturating_mul(5) / 2 {
                    let ratio = (cand_rss as f64) / (base_rss as f64);
                    telemetry.rss_regression_warning = Some(format!(
                        "Peak RSS spiked {ratio:.2}x above baseline ({cand_rss}KB vs {base_rss}KB — potential O(max_id)/DoS allocation)"
                    ));
                }
                let score_delta = compute_score_delta_with_quality(
                    &self.baseline_telemetry,
                    &telemetry,
                    weights,
                    warning_count,
                );
                EvalReport {
                    gate1,
                    telemetry: Some(telemetry),
                    score_delta,
                }
            }
            Err(err) => EvalReport {
                gate1: Gate1Result {
                    passed: false,
                    output_sha256: gate1.output_sha256,
                    frames_checked: corpus.frames.len(),
                    failure_reason: Some(err),
                    shrunk_counterexample_hex: None,
                    float_telemetry: None,
                },
                telemetry: None,
                score_delta: -100.0,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_candidate(
        &self,
        candidate_bin: &Path,
        work_dir: Option<&Path>,
        language: Language,
        binary_bytes: u64,
        corpus: &Corpus,
        warmup: usize,
        iterations: usize,
        weights: &ScoreWeights,
        budget_warnings: Vec<String>,
    ) -> EvalReport {
        let g1 = self.verify_gate1(candidate_bin, corpus);
        self.benchmark_gate2(
            candidate_bin,
            work_dir,
            language,
            binary_bytes,
            corpus,
            warmup,
            iterations,
            weights,
            g1,
            budget_warnings,
        )
    }

    fn find_and_shrink_mismatch(
        &self,
        candidate_bin: &Path,
        corpus: &Corpus,
        actual_raw: &[u8],
    ) -> Option<Vec<u8>> {
        if corpus.frames.is_empty() {
            return None;
        }

        let failing_idx = match decode_frame_slices(actual_raw) {
            Ok(actual_frames) => {
                if let Some(idx) = self
                    .expected_frames
                    .iter()
                    .zip(actual_frames.iter())
                    .position(|(exp, act)| exp.as_slice() != *act)
                {
                    Some(idx)
                } else if actual_frames.len() < self.expected_frames.len() {
                    // Candidate dropped trailing frames: first missing frame index
                    Some(actual_frames.len())
                } else if actual_frames.len() > self.expected_frames.len() {
                    // Candidate emitted extra frames: probe single frames, fallback to last
                    self.find_first_diverging_single_frame(candidate_bin, corpus)
                        .or_else(|| Some(corpus.frames.len().saturating_sub(1)))
                } else {
                    None
                }
            }
            Err(_) => {
                // Corrupt framing on candidate stdout: locate first single frame that diverges or corrupts
                self.find_first_diverging_single_frame(candidate_bin, corpus)
                    .or(Some(0))
            }
        }?;

        let initial_input = corpus.frames.get(failing_idx)?.clone();

        let mut single_wire = Vec::with_capacity(4 + initial_input.len());
        let shrunk = shrink_failing_input(initial_input, |payload| {
            single_wire.clear();
            single_wire.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            single_wire.extend_from_slice(payload);
            let Ok(exp) = run_binary_once(&self.binary_path, &single_wire, self.timeout_ms) else {
                return false;
            };
            match run_binary_once(candidate_bin, &single_wire, self.timeout_ms) {
                Ok(act) => act.stdout != exp.stdout,
                Err(_) => true,
            }
        });
        Some(shrunk)
    }

    fn find_first_diverging_single_frame(
        &self,
        candidate_bin: &Path,
        corpus: &Corpus,
    ) -> Option<usize> {
        for (idx, frame) in corpus.frames.iter().enumerate() {
            let single_wire = encode_frames(std::slice::from_ref(frame));
            let Ok(exp) = run_binary_once(&self.binary_path, &single_wire, self.timeout_ms) else {
                continue;
            };
            let diverges = match run_binary_once(candidate_bin, &single_wire, self.timeout_ms) {
                Ok(act) => act.stdout != exp.stdout,
                Err(_) => true,
            };
            if diverges {
                return Some(idx);
            }
        }
        None
    }
}

/// Positive score means improvement over baseline (e.g., +50.0, +10.0).
/// Automatically renormalizes weights when optional telemetry (e.g., `peak_rss_kb == 0`) is unavailable.
pub fn compute_score_delta(base: &Telemetry, cand: &Telemetry, w: &ScoreWeights) -> f64 {
    compute_score_delta_with_quality(base, cand, w, cand.warning_count)
}

/// Composite score with Gate 1.5 quality & anti-DoS adjustments:
/// - Compiler warnings deduct `2.0` pts each (capped at `-10.0` pts).
/// - Severe Peak RSS blowups (`> 2.5x` baseline) deduct `-25.0` pts to discourage `O(max_id)` memory bombs.
pub fn compute_score_delta_with_quality(
    base: &Telemetry,
    cand: &Telemetry,
    w: &ScoreWeights,
    warning_count: u32,
) -> f64 {
    let pct_improve = |b: f64, c: f64| -> f64 {
        if b <= 0.0 {
            0.0
        } else {
            ((b - c) / b).clamp(-2.0, 0.99)
        }
    };

    let total_weight = w.latency + w.memory + w.cpu_cycles + w.binary_size;
    if total_weight <= 0.0 {
        return 0.0;
    }

    let mut available_weight = 0.0;
    let mut weighted_sum = 0.0;

    let d_time = if base.median_ms > 0.0 {
        let d = pct_improve(base.median_ms, cand.median_ms);
        available_weight += w.latency;
        weighted_sum += w.latency * d;
        Some(d)
    } else {
        None
    };

    if base.hw.peak_rss_kb > 0 && cand.hw.peak_rss_kb > 0 {
        let d_mem = pct_improve(base.hw.peak_rss_kb as f64, cand.hw.peak_rss_kb as f64);
        available_weight += w.memory;
        weighted_sum += w.memory * d_mem;
    }

    match (base.hw.instructions, cand.hw.instructions) {
        (Some(b), Some(c)) if b > 0 => {
            let d_cpu = pct_improve(b as f64, c as f64);
            available_weight += w.cpu_cycles;
            weighted_sum += w.cpu_cycles * d_cpu;
        }
        _ => {
            if let Some(dt) = d_time {
                available_weight += w.cpu_cycles;
                weighted_sum += w.cpu_cycles * dt;
            }
        }
    }

    if base.binary_bytes > 0 {
        // Clamp binary-size regression at -0.5 so cross-language ports (e.g. 110 KB Blood -> 350 KB Rust std)
        // do not let fixed runtime size dwarf real latency or Peak RSS improvements.
        let d_bin =
            pct_improve(base.binary_bytes as f64, cand.binary_bytes as f64).clamp(-0.5, 0.99);
        available_weight += w.binary_size;
        weighted_sum += w.binary_size * d_bin;
    }

    if available_weight <= 0.0 {
        return 0.0;
    }

    let mut raw = weighted_sum * (total_weight / available_weight);
    // Gate 1.5 quality penalty for compiler warnings
    raw -= (warning_count.min(5) as f64) * 2.0;
    // Anti-DoS Peak RSS blowup guard (> 2.5x baseline)
    if base.hw.peak_rss_kb > 0 && cand.hw.peak_rss_kb > base.hw.peak_rss_kb.saturating_mul(5) / 2 {
        raw -= 25.0;
    }
    (raw * 10.0).round() / 10.0
}

/// Ordered IEEE-754 `f32` ULP distance for two finite values.
fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    fn to_ordered(x: f32) -> u32 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    }
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    to_ordered(a).abs_diff(to_ordered(b))
}

/// Verifies two framed `[u32_le len][f32_le * k]` streams under `OracleMode::BoundedFloatTolerance`.
/// Enforces exact frame counts, exact byte lengths (multiple of 4), strict NaN / signed-Inf parity,
/// and `abs_err <= max_abs_err || rel_err <= max_rel_err` for every finite element.
pub fn verify_f32_stream_tolerance(
    expected_raw: &[u8],
    actual_raw: &[u8],
    max_rel_err: f32,
    max_abs_err: f32,
) -> Result<FloatToleranceTelemetry, String> {
    if !max_rel_err.is_finite()
        || max_rel_err < 0.0
        || !max_abs_err.is_finite()
        || max_abs_err < 0.0
    {
        return Err("invalid negative or non-finite float tolerance bounds".into());
    }
    let exp_frames =
        decode_frame_slices(expected_raw).map_err(|e| format!("expected stream framing: {e}"))?;
    let act_frames =
        decode_frame_slices(actual_raw).map_err(|e| format!("candidate stream framing: {e}"))?;
    if exp_frames.len() != act_frames.len() {
        return Err(format!(
            "frame count mismatch (expected {}, got {})",
            exp_frames.len(),
            act_frames.len()
        ));
    }

    let mut worst_abs: f32 = 0.0;
    let mut worst_rel: f32 = 0.0;
    let mut worst_ulp: u32 = 0;
    let mut elements_checked: usize = 0;

    for (fi, (ef, af)) in exp_frames.iter().zip(act_frames.iter()).enumerate() {
        if ef.len() != af.len() {
            return Err(format!(
                "frame {fi} byte length mismatch (expected {}, got {})",
                ef.len(),
                af.len()
            ));
        }
        if ef.len() % 4 != 0 {
            return Err(format!(
                "frame {fi} byte length {} is not a multiple of 4 (f32)",
                ef.len()
            ));
        }
        let (ec, _) = ef.as_chunks::<4>();
        let (ac, _) = af.as_chunks::<4>();
        for (ei, (&eb, &ab)) in ec.iter().zip(ac.iter()).enumerate() {
            elements_checked = elements_checked.saturating_add(1);
            let ev = f32::from_le_bytes(eb);
            let av = f32::from_le_bytes(ab);
            if ev.is_nan() || av.is_nan() {
                if ev.is_nan() && av.is_nan() {
                    continue;
                }
                return Err(format!(
                    "frame {fi}[{ei}] NaN mismatch (expected {ev}, got {av})"
                ));
            }
            if ev.is_infinite() || av.is_infinite() {
                if ev == av {
                    continue;
                }
                return Err(format!(
                    "frame {fi}[{ei}] Inf mismatch (expected {ev}, got {av})"
                ));
            }
            let abs_err = (ev - av).abs();
            let denom = ev.abs().max(av.abs());
            let rel_err = if denom > 0.0 { abs_err / denom } else { 0.0 };
            let ulp = f32_ulp_distance(ev, av);
            worst_abs = worst_abs.max(abs_err);
            worst_rel = worst_rel.max(rel_err);
            worst_ulp = worst_ulp.max(ulp);
            if abs_err > max_abs_err && rel_err > max_rel_err {
                return Err(format!(
                    "frame {fi}[{ei}] float tolerance exceeded: expected={ev}, actual={av}, abs_err={abs_err:.3e} (> {max_abs_err:.3e}), rel_err={rel_err:.3e} (> {max_rel_err:.3e}), ulp={ulp}"
                ));
            }
        }
    }

    Ok(FloatToleranceTelemetry {
        max_abs_err: worst_abs,
        max_rel_err: worst_rel,
        max_ulp_diff: worst_ulp,
        elements_checked,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_delta_rewards_faster_smaller_candidate() {
        let base = Telemetry {
            min_ms: 9.0,
            median_ms: 10.0,
            p95_ms: 11.0,
            stddev_ms: 0.5,
            jitter_pct: 5.0,
            binary_bytes: 400_000,
            warning_count: 0,
            rss_regression_warning: None,
            hw: HardwareProfile {
                peak_rss_kb: 4000,
                instructions: Some(1_000_000),
                ..Default::default()
            },
        };
        let cand = Telemetry {
            min_ms: 4.5,
            median_ms: 5.0,
            p95_ms: 5.5,
            stddev_ms: 0.2,
            jitter_pct: 4.0,
            binary_bytes: 200_000,
            warning_count: 0,
            rss_regression_warning: None,
            hw: HardwareProfile {
                peak_rss_kb: 2000,
                instructions: Some(500_000),
                ..Default::default()
            },
        };
        let score = compute_score_delta(&base, &cand, &ScoreWeights::default());
        assert!((score - 50.0).abs() < 0.01);
    }

    #[test]
    fn score_delta_renormalizes_when_rss_unavailable() {
        let base = Telemetry {
            min_ms: 9.0,
            median_ms: 10.0,
            p95_ms: 11.0,
            stddev_ms: 0.5,
            jitter_pct: 5.0,
            binary_bytes: 400_000,
            warning_count: 0,
            rss_regression_warning: None,
            hw: HardwareProfile {
                peak_rss_kb: 0,
                instructions: None,
                ..Default::default()
            },
        };
        let cand = Telemetry {
            min_ms: 4.5,
            median_ms: 5.0,
            p95_ms: 5.5,
            stddev_ms: 0.2,
            jitter_pct: 4.0,
            binary_bytes: 200_000,
            warning_count: 0,
            rss_regression_warning: None,
            hw: HardwareProfile {
                peak_rss_kb: 0,
                instructions: None,
                ..Default::default()
            },
        };
        let score = compute_score_delta(&base, &cand, &ScoreWeights::default());
        assert!((score - 50.0).abs() < 0.01, "expected 50.0, got {score}");
    }

    #[test]
    fn score_delta_penalizes_compiler_warnings_and_rss_dos_spike() {
        let base = Telemetry {
            min_ms: 9.0,
            median_ms: 10.0,
            p95_ms: 11.0,
            stddev_ms: 0.5,
            jitter_pct: 5.0,
            binary_bytes: 400_000,
            warning_count: 0,
            rss_regression_warning: None,
            hw: HardwareProfile {
                peak_rss_kb: 1000,
                instructions: None,
                ..Default::default()
            },
        };
        let warned = Telemetry {
            warning_count: 3,
            ..base.clone()
        };
        let s_warn = compute_score_delta(&base, &warned, &ScoreWeights::default());
        assert!(
            (s_warn - (-6.0)).abs() < 0.01,
            "3 warnings must deduct 6.0 pts, got {s_warn}"
        );

        let mut rss_bomb = base.clone();
        rss_bomb.hw.peak_rss_kb = 4000; // 4x baseline -> triggers >2.5x anti-DoS penalty
        let s_bomb = compute_score_delta(&base, &rss_bomb, &ScoreWeights::default());
        assert!(
            s_bomb < -50.0,
            "4x RSS blowup must trigger strong anti-DoS penalty, got {s_bomb}"
        );
    }

    #[test]
    fn bounded_float_tolerance_accepts_small_ulp_reordering_and_reports_telemetry() {
        let exp = encode_frames(&[[1.0_f32, -2.5_f32, 100.0_f32, f32::NAN, f32::INFINITY]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()]);
        let act = encode_frames(&[[
            1.000001_f32,
            -2.500001_f32,
            100.0001_f32,
            f32::NAN,
            f32::INFINITY,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()]);
        let ft = verify_f32_stream_tolerance(&exp, &act, 1e-4, 1e-5)
            .expect("small reordering within tolerance must pass");
        assert_eq!(ft.elements_checked, 5);
        assert!(ft.max_abs_err <= 2e-4);
        assert!(ft.max_rel_err <= 1e-4);
        assert!(ft.max_ulp_diff > 0);
    }

    #[test]
    fn bounded_float_tolerance_rejects_nan_inf_mismatch_and_drift() {
        let exp_fin = encode_frames(&[1.0_f32.to_le_bytes().to_vec()]);
        let act_nan = encode_frames(&[f32::NAN.to_le_bytes().to_vec()]);
        let err_nan = verify_f32_stream_tolerance(&exp_fin, &act_nan, 1e-3, 1e-3)
            .expect_err("NaN vs finite must fail");
        assert!(err_nan.contains("NaN mismatch"));

        let exp_inf = encode_frames(&[f32::INFINITY.to_le_bytes().to_vec()]);
        let act_ninf = encode_frames(&[f32::NEG_INFINITY.to_le_bytes().to_vec()]);
        let err_inf = verify_f32_stream_tolerance(&exp_inf, &act_ninf, 1e-3, 1e-3)
            .expect_err("+Inf vs -Inf must fail");
        assert!(err_inf.contains("Inf mismatch"));

        let act_drift = encode_frames(&[1.05_f32.to_le_bytes().to_vec()]);
        let err_drift = verify_f32_stream_tolerance(&exp_fin, &act_drift, 1e-3, 1e-3)
            .expect_err("5% drift must fail 1e-3 tolerance");
        assert!(err_drift.contains("float tolerance exceeded"));
    }
}
