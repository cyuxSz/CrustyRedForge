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
use std::path::Path;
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate1Result {
    pub passed: bool,
    pub output_sha256: String,
    pub frames_checked: usize,
    pub failure_reason: Option<String>,
    pub shrunk_counterexample_hex: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Telemetry {
    pub min_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub stddev_ms: f64,
    pub binary_bytes: u64,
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
}

pub struct RunCapture {
    pub stdout: Vec<u8>,
    pub stderr: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinuxSandbox {
    BwrapAndPrlimit,
    PrlimitOnly,
    BwrapOnly,
    None,
}

fn detect_linux_sandbox() -> LinuxSandbox {
    static SANDBOX: OnceLock<LinuxSandbox> = OnceLock::new();
    *SANDBOX.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            return LinuxSandbox::None;
        }
        let has_prlimit = Command::new("prlimit")
            .args(["--cpu=5", "--", "true"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let has_bwrap = Command::new("bwrap")
            .args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--die-with-parent",
                "--",
                "true",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

        match (has_bwrap, has_prlimit) {
            (true, true) => LinuxSandbox::BwrapAndPrlimit,
            (false, true) => LinuxSandbox::PrlimitOnly,
            (true, false) => LinuxSandbox::BwrapOnly,
            (false, false) => LinuxSandbox::None,
        }
    })
}

fn build_sandboxed_command(binary: &Path, timeout_ms: u64) -> Command {
    let cpu_secs = (timeout_ms.div_ceil(1000)).max(2);
    // 2 GiB virtual address space cap for untrusted candidate binaries
    let as_bytes: u64 = 2 * 1024 * 1024 * 1024;
    match detect_linux_sandbox() {
        LinuxSandbox::BwrapAndPrlimit => {
            let mut cmd = Command::new("bwrap");
            cmd.args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--die-with-parent",
                "--",
                "prlimit",
                &format!("--as={as_bytes}"),
                &format!("--cpu={cpu_secs}"),
                "--",
            ])
            .arg(binary);
            cmd
        }
        LinuxSandbox::PrlimitOnly => {
            let mut cmd = Command::new("prlimit");
            cmd.args([
                &format!("--as={as_bytes}"),
                &format!("--cpu={cpu_secs}"),
                "--",
            ])
            .arg(binary);
            cmd
        }
        LinuxSandbox::BwrapOnly => {
            let mut cmd = Command::new("bwrap");
            cmd.args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--die-with-parent",
                "--",
            ])
            .arg(binary);
            cmd
        }
        LinuxSandbox::None => Command::new(binary),
    }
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
    let t0 = Instant::now();
    let mut cmd = build_sandboxed_command(binary, timeout_ms);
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
fn run_binary_once_from_file(
    binary: &Path,
    stdin_file: &TempInputFile,
    timeout_ms: u64,
) -> Result<RunCapture, String> {
    let stdin_stdio = stdin_file
        .open_stdio()
        .ok_or_else(|| "failed opening shared stdin temp file".to_string())?;
    let t0 = Instant::now();
    let mut cmd = build_sandboxed_command(binary, timeout_ms);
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
    let shared_in = TempInputFile::create(wire_input);
    let run_once = || match &shared_in {
        Some(tf) => run_binary_once_from_file(binary, tf, timeout_ms),
        None => run_binary_once(binary, wire_input, timeout_ms),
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

    let hw = match &shared_in {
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
            binary_bytes,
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
    /// `execve` startup noise.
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
        let expected_raw = if scale == 1 {
            None
        } else {
            Some(run_binary_once(binary_path, &gate1_wire, timeout_ms)?.stdout)
        };

        let bench_wire = scale_wire_stream(&gate1_wire, scale);
        let (bench_raw, baseline_telemetry) = benchmark_binary(
            binary_path,
            work_dir,
            language,
            &bench_wire,
            binary_bytes,
            warmup,
            iterations,
            timeout_ms,
            Vec::new(),
        )?;

        let expected_raw = expected_raw.unwrap_or(bench_raw);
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
        })
    }

    /// Gate 1 only (can run concurrently across candidates).
    pub fn verify_gate1(&self, candidate_bin: &Path, corpus: &Corpus) -> Gate1Result {
        let wire = corpus.encode_wire();
        let cap = match run_binary_once(candidate_bin, &wire, self.timeout_ms) {
            Ok(c) => c,
            Err(err) => {
                return Gate1Result {
                    passed: false,
                    output_sha256: String::new(),
                    frames_checked: 0,
                    failure_reason: Some(err),
                    shrunk_counterexample_hex: None,
                };
            }
        };

        let actual_sha = sha256_hex(&cap.stdout);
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
            };
        }

        Gate1Result {
            passed: true,
            output_sha256: actual_sha,
            frames_checked: corpus.frames.len(),
            failure_reason: None,
            shrunk_counterexample_hex: None,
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
        if !gate1.passed {
            return EvalReport {
                gate1,
                telemetry: None,
                score_delta: -100.0,
            };
        }

        let wire = scale_wire_stream(&corpus.encode_wire(), self.bench_scale);
        let expected_bench_raw = scale_wire_stream(&self.expected_raw, self.bench_scale);
        match benchmark_binary(
            candidate_bin,
            work_dir,
            language,
            &wire,
            binary_bytes,
            warmup,
            iterations,
            self.timeout_ms,
            budget_warnings,
        ) {
            Ok((bench_out, telemetry)) => {
                if bench_out != expected_bench_raw {
                    return EvalReport {
                        gate1: Gate1Result {
                            passed: false,
                            output_sha256: sha256_hex(&bench_out),
                            frames_checked: corpus.frames.len(),
                            failure_reason: Some(
                                "non-deterministic output during benchmark".into(),
                            ),
                            shrunk_counterexample_hex: None,
                        },
                        telemetry: None,
                        score_delta: -100.0,
                    };
                }
                let score_delta =
                    compute_score_delta(&self.baseline_telemetry, &telemetry, weights);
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

    let raw = weighted_sum * (total_weight / available_weight);
    (raw * 10.0).round() / 10.0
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
            binary_bytes: 400_000,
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
            binary_bytes: 200_000,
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
            binary_bytes: 400_000,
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
            binary_bytes: 200_000,
            hw: HardwareProfile {
                peak_rss_kb: 0,
                instructions: None,
                ..Default::default()
            },
        };
        let score = compute_score_delta(&base, &cand, &ScoreWeights::default());
        assert!((score - 50.0).abs() < 0.01, "expected 50.0, got {score}");
    }
}
