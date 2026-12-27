#![forbid(unsafe_code)]

use crate::contract::Language;
use crate::corpus::{
    Corpus, decode_frame_slices, decode_frames, encode_frames, shrink_failing_input,
};
use crate::profiler::{
    HardwareProfile, TempInputFile, collect_hardware_profile, collect_hardware_profile_with_file,
};
pub use crate::sandbox::RunPolicy;
use crate::sandbox::SandboxedRun;
use crate::supervisor::{Limits, StdinSource, run_supervised};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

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
    /// Optional Gate 2 corpus multiplier (>1 scales stream work above `execve` startup noise).
    pub bench_scale: usize,
    gate1_wire: Vec<u8>,
    bench_wire: Vec<u8>,
    expected_bench_sha256: String,
    expected_bench_len: usize,
    baseline_policy: RunPolicy,
    shared_gate1_in: Option<TempInputFile>,
    shared_bench_in: Option<TempInputFile>,
}

pub struct RunCapture {
    pub stdout: Vec<u8>,
    pub stderr: String,
    pub elapsed_ms: f64,
}

/// Runs a binary isolated and supervised: `timeout_ms` and the output caps of the policy are
/// enforced by a watchdog, without polling.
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
    run_isolated(
        binary,
        StdinSource::Bytes(wire_input.to_vec()),
        timeout_ms,
        policy,
    )
}

/// Runs a binary reading stdin directly from an existing `TempInputFile` (zero per-iteration
/// clones or writer threads).
fn run_binary_once_from_file_with_policy(
    binary: &Path,
    stdin_file: &TempInputFile,
    timeout_ms: u64,
    policy: RunPolicy,
) -> Result<RunCapture, String> {
    let stdin = stdin_file
        .open_stdio()
        .ok_or_else(|| "failed opening shared stdin temp file".to_string())?;
    run_isolated(binary, StdinSource::Handle(stdin), timeout_ms, policy)
}

fn run_isolated(
    binary: &Path,
    stdin: StdinSource,
    timeout_ms: u64,
    policy: RunPolicy,
) -> Result<RunCapture, String> {
    let cmd = SandboxedRun::new(binary, timeout_ms, policy).into_command();
    let limits = Limits {
        max_stdout_bytes: policy.max_stdout_bytes,
        ..Limits::with_timeout(timeout_ms)
    };
    let out = run_supervised(cmd, stdin, true, &limits)?;
    if !out.status.success() {
        let code = out
            .status
            .code()
            .map_or_else(|| "signal".into(), |n| n.to_string());
        return Err(format!(
            "non-zero exit: {code}\n{}",
            crate::sandbox::untrusted_output(&out.stderr)
        ));
    }
    Ok(RunCapture {
        stdout: out.stdout,
        stderr: out.stderr,
        elapsed_ms: out.elapsed_ms,
    })
}

fn mismatch(expected: &[u8], actual: &[u8]) -> String {
    let offset = expected
        .iter()
        .zip(actual)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| expected.len().min(actual.len()));
    format!(
        "bit-for-bit divergence: offset={offset} expected_len={} actual_len={}",
        expected.len(),
        actual.len()
    )
}

/// Only reconstruct known fields. Old history rows may contain arbitrary stderr.
pub fn runtime_feedback(reason: &str) -> String {
    let line = reason.lines().next().unwrap_or_default();
    if let Some(code) = line.strip_prefix("non-zero exit: ")
        && let Ok(code) = code.parse::<i32>()
    {
        return format!("non-zero exit: {code}");
    }
    if let Some(fields) = line.strip_prefix("bit-for-bit divergence: offset=")
        && let Some((offset, lens)) = fields.split_once(" expected_len=")
        && let Some((expected, actual)) = lens.split_once(" actual_len=")
        && let (Ok(offset), Ok(expected), Ok(actual)) = (
            offset.parse::<usize>(),
            expected.parse::<usize>(),
            actual.parse::<usize>(),
        )
    {
        return format!(
            "bit-for-bit divergence: offset={offset} expected_len={expected} actual_len={actual}"
        );
    }
    for class in [
        "non-zero exit",
        "bit-for-bit divergence",
        "timeout exceeded",
        "stdout exceeded",
        "stderr exceeded",
        "non-deterministic output",
        "Compiler",
    ] {
        if line.starts_with(class) {
            return class.into();
        }
    }
    "execution failed".into()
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
        RunPolicy::for_gate2(language),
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
    policy: RunPolicy,
) -> Result<(Vec<u8>, Telemetry), String> {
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

fn baseline_policy(language: Language) -> Result<RunPolicy, String> {
    let mut policy = RunPolicy::for_gate2(language);
    if let Some(value) = std::env::var_os("REDFORGE_BASELINE_MAX_STDOUT_BYTES") {
        policy.max_stdout_bytes = value
            .to_str()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .ok_or("REDFORGE_BASELINE_MAX_STDOUT_BYTES must be a positive byte count")?;
    }
    Ok(policy)
}

fn scaled_policy(policy: RunPolicy, bytes: usize, scale: usize) -> Result<RunPolicy, String> {
    let expected = bytes.checked_mul(scale).ok_or("output size overflow")?;
    Ok(policy.expecting_stdout(expected))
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
    /// so Gate 1 runs on the exact corpus while Gate 2 benchmarks fresh frames to overcome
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

        let base_policy = baseline_policy(language)?;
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

        let bench_policy = match &expected_raw {
            Some(raw) => scaled_policy(base_policy, raw.len(), scale)?,
            None => base_policy,
        };
        let bench_wire = corpus.scaled_wire(scale);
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
            bench_policy,
        )?;

        let expected_bench_sha256 = sha256_hex(&bench_raw);
        let expected_bench_len = bench_raw.len();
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
            gate1_wire,
            bench_wire,
            expected_bench_sha256,
            expected_bench_len,
            baseline_policy: base_policy,
            shared_gate1_in,
            shared_bench_in,
        })
    }

    /// Keep the single-size duel if the optional larger run misses its deadline.
    pub(crate) fn prepare_large_duel(
        &mut self,
        corpus: &Corpus,
        scale: usize,
    ) -> Result<(), String> {
        let policy = scaled_policy(self.baseline_policy, self.expected_raw.len(), scale)?;
        let wire = corpus.scaled_wire(scale);
        let file = TempInputFile::create(&wire);
        let run = match &file {
            Some(tf) => run_binary_once_from_file_with_policy(
                &self.binary_path,
                tf,
                self.timeout_ms,
                policy,
            ),
            None => run_binary_once_with_policy(&self.binary_path, &wire, self.timeout_ms, policy),
        };
        let cap = match run {
            Ok(cap) => cap,
            Err(e) if e.starts_with("timeout exceeded (") => return Ok(()),
            Err(e) => return Err(e),
        };
        self.expected_bench_sha256 = sha256_hex(&cap.stdout);
        self.expected_bench_len = cap.stdout.len();
        self.bench_wire = wire;
        self.shared_bench_in = file;
        self.bench_scale = scale;
        Ok(())
    }

    /// One run on the exact corpus or on the scaled one: the original without `language`, else a
    /// candidate under the policy of its language.
    pub(crate) fn run_paired(
        &self,
        binary: &Path,
        language: Option<Language>,
        scaled: bool,
    ) -> Result<RunCapture, String> {
        let (wire, file, expected_len) = if scaled && self.bench_scale > 1 {
            (
                &self.bench_wire,
                self.shared_bench_in.as_ref(),
                self.expected_bench_len,
            )
        } else {
            (
                &self.gate1_wire,
                self.shared_gate1_in.as_ref(),
                self.expected_raw.len(),
            )
        };
        let policy = language
            .map_or(self.baseline_policy, RunPolicy::for_gate2)
            .expecting_stdout(expected_len);
        match file {
            Some(tf) => run_binary_once_from_file_with_policy(binary, tf, self.timeout_ms, policy),
            None => run_binary_once_with_policy(binary, wire, self.timeout_ms, policy),
        }
    }

    pub(crate) fn expected_bench_digest(&self) -> &str {
        &self.expected_bench_sha256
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
        let policy =
            RunPolicy::for_gate1(language, strict).expecting_stdout(self.expected_raw.len());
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
                };
            }
        };

        let actual_sha = sha256_hex(&cap.stdout);
        if cap.stdout != self.expected_raw {
            let shrunk = self.find_and_shrink_mismatch(candidate_bin, corpus, &cap.stdout, policy);
            return Gate1Result {
                passed: false,
                output_sha256: actual_sha.clone(),
                frames_checked: corpus.frames.len(),
                failure_reason: Some(mismatch(&self.expected_raw, &cap.stdout)),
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
            RunPolicy::for_gate2(language).expecting_stdout(self.expected_bench_len),
        ) {
            Ok((bench_out, mut telemetry)) => {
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
                        },
                        telemetry: None,
                        score_delta: -100.0,
                    };
                }
                telemetry.warning_count = warning_count;
                let base_rss = self.baseline_telemetry.hw.peak_rss_kb;
                let cand_rss = telemetry.hw.peak_rss_kb;
                if base_rss == 0 || cand_rss == 0 {
                    telemetry.rss_regression_warning = Some("Peak RSS unavailable for baseline or candidate; memory gain counted as zero".into());
                } else if cand_rss > base_rss.saturating_mul(5) / 2 {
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

    /// Whether the candidate answers `wire` differently from the baseline. Both run under the
    /// policy of their own language: under the plain one an ASan build cannot even start, which
    /// would make every input look like a counterexample.
    fn diverges_on(&self, candidate_bin: &Path, wire: &[u8], policy: RunPolicy) -> bool {
        let Ok(exp) = run_binary_once_with_policy(
            &self.binary_path,
            wire,
            self.timeout_ms,
            self.baseline_policy,
        ) else {
            return false;
        };
        match run_binary_once_with_policy(candidate_bin, wire, self.timeout_ms, policy) {
            Ok(act) => act.stdout != exp.stdout,
            Err(_) => true,
        }
    }

    fn find_and_shrink_mismatch(
        &self,
        candidate_bin: &Path,
        corpus: &Corpus,
        actual_raw: &[u8],
        policy: RunPolicy,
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
                    self.find_first_diverging_single_frame(candidate_bin, corpus, policy)
                        .or_else(|| Some(corpus.frames.len().saturating_sub(1)))
                } else {
                    None
                }
            }
            Err(_) => {
                // Corrupt framing on candidate stdout: locate first single frame that diverges or corrupts
                self.find_first_diverging_single_frame(candidate_bin, corpus, policy)
                    .or(Some(0))
            }
        }?;

        let initial_input = corpus.frames.get(failing_idx)?.clone();

        let mut single_wire = Vec::with_capacity(4 + initial_input.len());
        let shrunk = shrink_failing_input(initial_input, |payload| {
            single_wire.clear();
            single_wire.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            single_wire.extend_from_slice(payload);
            self.diverges_on(candidate_bin, &single_wire, policy)
        });
        Some(shrunk)
    }

    fn find_first_diverging_single_frame(
        &self,
        candidate_bin: &Path,
        corpus: &Corpus,
        policy: RunPolicy,
    ) -> Option<usize> {
        for (idx, frame) in corpus.frames.iter().enumerate() {
            let single_wire = encode_frames(std::slice::from_ref(frame));
            if self.diverges_on(candidate_bin, &single_wire, policy) {
                return Some(idx);
            }
        }
        None
    }
}

/// Positive score means improvement over baseline (e.g., +50.0, +10.0).
/// Missing RSS contributes zero without redistributing its weight.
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

    let mut available_weight = w.memory;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repair_metadata_never_contains_candidate_bytes() {
        for (actual, offset) in [(b"acSECRET".as_slice(), 1), (b"ab", 2), (b"a", 1)] {
            let reason = mismatch(b"abc", actual);
            assert_eq!(
                runtime_feedback(&reason),
                format!(
                    "bit-for-bit divergence: offset={offset} expected_len=3 actual_len={}",
                    actual.len()
                )
            );
        }
        let local = crate::sandbox::untrusted_output(&"SECRET\n".repeat(2000));
        assert!(local.contains("untrusted") && local.len() < 4200);
        assert_eq!(
            runtime_feedback(&format!("non-zero exit: 7\n{local}")),
            "non-zero exit: 7"
        );
        assert_eq!(
            runtime_feedback("non-zero exit (Some(1)): SECRET"),
            "non-zero exit"
        );
    }

    #[test]
    fn scaled_stdout_budget_tracks_the_answer_without_clipping() {
        let mib = 1024 * 1024;
        let policy = RunPolicy::default();
        let scaled = scaled_policy(policy, 40 * mib, 8).unwrap();
        assert_eq!(scaled.max_stdout_bytes, 641 * mib);
        assert_eq!(policy.expecting_stdout(10).max_stdout_bytes, mib + 20);
        assert!(scaled_policy(policy, usize::MAX, 2).is_err());
    }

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
    fn missing_rss_scores_like_unchanged_memory() {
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
        assert_eq!(score, 32.5);
        let mut measured_base = base.clone();
        let mut measured_cand = cand.clone();
        measured_base.hw.peak_rss_kb = 1024;
        measured_cand.hw.peak_rss_kb = 1024;
        for (b, c) in [
            (&measured_base, &cand),
            (&base, &measured_cand),
            (&measured_base, &measured_cand),
        ] {
            assert_eq!(score, compute_score_delta(b, c, &ScoreWeights::default()));
        }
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
}
