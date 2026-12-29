#![forbid(unsafe_code)]

use crate::contract::Language;
use crate::corpus::{Corpus, decode_frame_slices, decode_frames, shrink_chunks};
use crate::profiler::{
    HardwareProfile, TempInputFile, collect_hardware_profile, collect_hardware_profile_with_file,
    count_heap_requests, measure_peak_rss_kb,
};
pub use crate::sandbox::RunPolicy;
use crate::sandbox::SandboxedRun;
use crate::supervisor::{Limits, StdinSource, run_supervised};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreWeights {
    pub latency: f64,
    pub memory: f64,
    pub cpu_cycles: f64,
    pub binary_size: f64,
    /// Lines a winner may not cross.
    #[serde(default)]
    pub limits: crate::goal::Limits,
}

impl Default for ScoreWeights {
    fn default() -> Self {
        Self {
            latency: 45.0,
            memory: 35.0,
            cpu_cycles: 10.0,
            binary_size: 10.0,
            limits: Default::default(),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shrunk_counterexample_sequence_hex: Option<Vec<String>>,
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
    pub(crate) gate1_wire: Vec<u8>,
    replaced_boundaries: bool,
    /// Empty when a file already holds these bytes.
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

fn frame_position(mut wire: &[u8], mut offset: usize) -> Option<(usize, &'static str, usize)> {
    let mut frame = 0;
    while !wire.is_empty() {
        let len = u32::from_le_bytes(wire.get(..4)?.try_into().ok()?) as usize;
        let size = len.checked_add(4)?;
        let rest = wire.get(size..)?;
        if offset < 4 {
            return Some((frame, "header_offset", offset));
        }
        if offset < size {
            return Some((frame, "frame_offset", offset - 4));
        }
        offset -= size;
        wire = rest;
        frame += 1;
    }
    None
}

pub(crate) fn first_difference(expected: &[u8], actual: &[u8]) -> usize {
    expected
        .iter()
        .zip(actual)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| expected.len().min(actual.len()))
}

fn mismatch(expected: &[u8], actual: &[u8]) -> String {
    let offset = first_difference(expected, actual);
    let byte = |data: &[u8]| {
        data.get(offset)
            .map_or_else(|| "end".into(), |b| format!("{b:02x}"))
    };
    let mut reason = format!(
        "bit-for-bit divergence: offset={offset} expected_len={} actual_len={} expected_byte={} actual_byte={}",
        expected.len(),
        actual.len(),
        byte(expected),
        byte(actual)
    );
    if let Some((frame, field, pos)) =
        frame_position(expected, offset).or_else(|| frame_position(actual, offset))
    {
        reason.push_str(&format!(" frame={frame} {field}={pos}"));
    }
    reason
}

fn feedback_byte(value: &str) -> Option<String> {
    if value == "end" {
        return Some("end".into());
    }
    if value.len() != 2 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("{:02x}", u8::from_str_radix(value, 16).ok()?))
}

/// Only reconstruct known fields. Old history rows may contain arbitrary stderr.
pub fn runtime_feedback(reason: &str) -> String {
    let line = reason.lines().next().unwrap_or_default();
    if let Some(code) = line.strip_prefix("non-zero exit: ")
        && let Ok(code) = code.parse::<i32>()
    {
        return format!("non-zero exit: {code}");
    }
    if let Some(fields) = line.strip_prefix("bit-for-bit divergence: ") {
        let mut parts = fields.split_ascii_whitespace();
        let number = |field: &str, key: &str| field.strip_prefix(key)?.parse::<usize>().ok();
        if let (Some(offset), Some(expected), Some(actual)) = (
            parts.next().and_then(|s| number(s, "offset=")),
            parts.next().and_then(|s| number(s, "expected_len=")),
            parts.next().and_then(|s| number(s, "actual_len=")),
        ) {
            let mut text = format!(
                "bit-for-bit divergence: offset={offset} expected_len={expected} actual_len={actual}"
            );
            if let Some(exp) = parts
                .next()
                .and_then(|s| s.strip_prefix("expected_byte="))
                .and_then(feedback_byte)
                && let Some(act) = parts
                    .next()
                    .and_then(|s| s.strip_prefix("actual_byte="))
                    .and_then(feedback_byte)
            {
                text.push_str(&format!(" expected_byte={exp} actual_byte={act}"));
                if let Some(frame) = parts.next().and_then(|s| number(s, "frame="))
                    && let Some(position) = parts.next()
                {
                    if let Some(pos) = number(position, "frame_offset=") {
                        text.push_str(&format!(" frame={frame} frame_offset={pos}"));
                    } else if let Some(pos @ 0..=3) = number(position, "header_offset=") {
                        text.push_str(&format!(" frame={frame} header_offset={pos}"));
                    }
                }
            }
            return text;
        }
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
    for iteration in 0..iterations.max(1) {
        let cap = run_once()?;
        if (warmup > 0 || iteration > 0) && cap.stdout != last_out {
            return Err("non-deterministic output detected across repeated runs!".into());
        }
        last_out = cap.stdout;
        last_stderr = cap.stderr;
        samples.push(cap.elapsed_ms);
    }

    samples.sort_by(|a, b| a.total_cmp(b));
    let min_ms = samples[0];
    let median_ms = crate::duel::median(&samples);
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
    if let Some(value) = crate::legacy::env_var("BASELINE_MAX_STDOUT_BYTES") {
        policy.max_stdout_bytes = value
            .parse()
            .ok()
            .filter(|&n| n > 0)
            .ok_or("KOVAL_BASELINE_MAX_STDOUT_BYTES must be a positive byte count")?;
    }
    Ok(policy)
}

/// Room for the larger run of the original. Its answer can grow faster than its input, so the
/// estimate only raises the usual limit.
fn scaled_policy(policy: RunPolicy, bytes: usize, scale: usize) -> Result<RunPolicy, String> {
    let expected = bytes.checked_mul(scale).ok_or("output size overflow")?;
    let mut scaled = policy.expecting_stdout(expected);
    scaled.max_stdout_bytes = scaled.max_stdout_bytes.max(policy.max_stdout_bytes);
    Ok(scaled)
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
        let establish = |inputs: &Corpus| {
            Self::establish_exact(
                binary_path,
                work_dir,
                language,
                binary_bytes,
                inputs,
                warmup,
                iterations,
                timeout_ms,
                bench_scale,
            )
        };
        match establish(corpus) {
            Err(first) => {
                let Some(fallback) = corpus.without_boundaries() else {
                    return Err(first);
                };
                let mut oracle = establish(&fallback).map_err(|_| first)?;
                oracle.replaced_boundaries = true;
                eprintln!("Baseline rejected generated boundaries. Using replacement inputs.");
                Ok(oracle)
            }
            ok => ok,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn establish_exact(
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
        let (mut bench_wire, mut shared_bench_in) = (Vec::new(), None);
        if scale > 1 {
            bench_wire = corpus.scaled_wire(scale);
            shared_bench_in = TempInputFile::create(&bench_wire);
            if shared_bench_in.is_some() {
                bench_wire = Vec::new();
            }
        }
        let bench_tf = if scale == 1 {
            shared_gate1_in.as_ref()
        } else {
            shared_bench_in.as_ref()
        };

        let (bench_raw, baseline_telemetry) = benchmark_binary_with_file(
            binary_path,
            work_dir,
            language,
            if scale == 1 { &gate1_wire } else { &bench_wire },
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
        // Scaled timings and single-run setups do not check the exact wire twice.
        if (scale > 1 || (warmup == 0 && iterations <= 1))
            && corpus.has_boundaries()
            && run_binary_once_with_policy(binary_path, &gate1_wire, timeout_ms, base_policy)?
                .stdout
                != expected_raw
        {
            return Err("non-deterministic baseline output".into());
        }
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
            replaced_boundaries: false,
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
        let fallback = self
            .replaced_boundaries
            .then(|| corpus.without_boundaries())
            .flatten();
        let wire = fallback.as_ref().unwrap_or(corpus).scaled_wire(scale);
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
        self.bench_wire = if file.is_some() { Vec::new() } else { wire };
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

    /// Peak memory of one side of a duel on the exact corpus.
    pub(crate) fn peak_memory_kb(&self, binary: &Path, language: Option<Language>) -> Option<u64> {
        let policy = language.map_or(self.baseline_policy, RunPolicy::for_gate2);
        let input = self.shared_gate1_in.as_ref()?;
        measure_peak_rss_kb(binary, input, self.timeout_ms, policy)
    }

    pub(crate) fn heap_requests(&self, binary: &Path, language: Language) -> Option<u64> {
        count_heap_requests(
            binary,
            language,
            self.shared_gate1_in.as_ref()?,
            self.timeout_ms,
        )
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
                    shrunk_counterexample_sequence_hex: None,
                };
            }
        };

        let actual_sha = sha256_hex(&cap.stdout);
        if cap.stdout != self.expected_raw {
            let shrunk = self.find_and_shrink_mismatch(candidate_bin, &cap.stdout, policy);
            let (single, sequence) = match shrunk {
                Some(mut frames) if frames.len() == 1 => (frames.pop(), None),
                other => (None, other),
            };
            return Gate1Result {
                passed: false,
                output_sha256: actual_sha.clone(),
                frames_checked: corpus.frames.len(),
                failure_reason: Some(mismatch(&self.expected_raw, &cap.stdout)),
                shrunk_counterexample_hex: single,
                shrunk_counterexample_sequence_hex: sequence,
            };
        }

        Gate1Result {
            passed: true,
            output_sha256: actual_sha,
            frames_checked: corpus.frames.len(),
            failure_reason: None,
            shrunk_counterexample_hex: None,
            shrunk_counterexample_sequence_hex: None,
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

        let (bench_wire, bench_tf) = if self.bench_scale == 1 {
            (&self.gate1_wire, self.shared_gate1_in.as_ref())
        } else {
            (&self.bench_wire, self.shared_bench_in.as_ref())
        };

        match benchmark_binary_with_file(
            candidate_bin,
            work_dir,
            language,
            bench_wire,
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
                            shrunk_counterexample_sequence_hex: None,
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
                    shrunk_counterexample_sequence_hex: None,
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
        actual_raw: &[u8],
        policy: RunPolicy,
    ) -> Option<Vec<String>> {
        // Reserve one pair of executions and a second for the final replay.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut probes = 127;
        let mut wire = Vec::new();
        let mut diverges = |frames: &[&[u8]],
                            replacement: Option<(usize, &[u8])>,
                            replay: bool|
         -> Option<bool> {
            if frames.is_empty() {
                return Some(false);
            }
            let stop = if replay {
                deadline
            } else {
                if probes == 0 {
                    return None;
                }
                probes -= 1;
                deadline - Duration::from_secs(1)
            };
            let timeout = || {
                let remaining = stop.saturating_duration_since(Instant::now()).as_millis() as u64;
                // The supervisor enforces a minimum timeout of 250 ms.
                (remaining >= 250).then_some(remaining.min(self.timeout_ms))
            };
            timeout()?;
            wire.clear();
            for (idx, &original) in frames.iter().enumerate() {
                let frame = match replacement {
                    Some((i, bytes)) if i == idx => bytes,
                    _ => original,
                };
                wire.extend_from_slice(&u32::try_from(frame.len()).ok()?.to_le_bytes());
                wire.extend_from_slice(frame);
            }
            let Ok(exp) = run_binary_once_with_policy(
                &self.binary_path,
                &wire,
                timeout()?,
                self.baseline_policy,
            ) else {
                return Some(false);
            };
            if !matches!(decode_frame_slices(&exp.stdout), Ok(out) if out.len() == frames.len()) {
                return Some(false);
            }
            let mut capped = policy.expecting_stdout(exp.stdout.len());
            capped.max_stdout_bytes = capped.max_stdout_bytes.min(policy.max_stdout_bytes);
            let act = run_binary_once_with_policy(candidate_bin, &wire, timeout()?, capped);
            // A crash, a timeout or a capped output cannot confirm a byte difference.
            Some(Instant::now() <= stop && act.is_ok_and(|out| out.stdout != exp.stdout))
        };

        // Use the actual input stream, including any baseline replacements.
        let mut frames = decode_frame_slices(&self.gate1_wire).ok()?;
        let offset = first_difference(&self.expected_raw, actual_raw);
        let index = frame_position(&self.expected_raw, offset)
            .map_or_else(|| frames.len().saturating_sub(1), |(idx, _, _)| idx);
        let single = [*frames.get(index)?];
        if diverges(&single, None, false)? {
            frames = single.to_vec();
        } else {
            frames = shrink_chunks(frames, |subset| diverges(subset, None, false));
        }

        let mut reduced = vec![Vec::new(); frames.len()];
        for (index, payload) in reduced.iter_mut().enumerate() {
            let mut exhausted = false;
            *payload = shrink_chunks(frames[index].to_vec(), |bytes| {
                let verdict = diverges(&frames, Some((index, bytes)), false);
                exhausted = verdict.is_none();
                verdict
            });
            frames[index] = payload.as_slice();
            if exhausted {
                break;
            }
        }
        diverges(&frames, None, true)?.then(|| frames.into_iter().map(hex::encode).collect())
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

    // What could not be measured counts as unchanged, so its weight never goes to the rest.
    let mut available_weight = w.memory + w.cpu_cycles;
    let mut weighted_sum = 0.0;

    if base.median_ms > 0.0 {
        let d = pct_improve(base.median_ms, cand.median_ms);
        available_weight += w.latency;
        weighted_sum += w.latency * d;
    }

    if base.hw.peak_rss_kb > 0 && cand.hw.peak_rss_kb > 0 {
        let d_mem = pct_improve(base.hw.peak_rss_kb as f64, cand.hw.peak_rss_kb as f64);
        weighted_sum += w.memory * d_mem;
    }

    if let (Some(b), Some(c)) = (base.hw.instructions, cand.hw.instructions)
        && b > 0
    {
        weighted_sum += w.cpu_cycles * pct_improve(b as f64, c as f64);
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
    fn legacy_gate_results_keep_the_single_payload() {
        let gate: Gate1Result = serde_json::from_str(
            r#"{
            "passed":false, "output_sha256":"", "frames_checked":1,
            "failure_reason":null, "shrunk_counterexample_hex":"5a"
        }"#,
        )
        .unwrap();
        assert_eq!(gate.shrunk_counterexample_hex.as_deref(), Some("5a"));
        assert!(gate.shrunk_counterexample_sequence_hex.is_none());
    }

    #[test]
    fn repair_metadata_only_exposes_the_differing_byte() {
        let old = "bit-for-bit divergence: offset=1 expected_len=3 actual_len=4";
        assert_eq!(runtime_feedback(old), old);
        for extra in [
            "expected_byte=61 actual_byte=SECRET",
            "expected_byte=61 actual_byte=0000",
            "expected_byte=61 actual_byte=+1",
        ] {
            assert_eq!(runtime_feedback(&format!("{old} {extra}")), old);
        }
        let expected = crate::corpus::encode_frames(&[vec![], b"abc".to_vec()]);
        let mut changed = expected.clone();
        changed[9] = 0xfe;
        let reason = mismatch(&expected, &changed);
        assert_eq!(
            reason,
            "bit-for-bit divergence: offset=9 expected_len=11 actual_len=11 expected_byte=62 actual_byte=fe frame=1 frame_offset=1"
        );
        assert_eq!(runtime_feedback(&format!("{reason} SECRET")), reason);
        assert_eq!(
            runtime_feedback(&reason.replace("frame=1", "frame=SECRET")),
            reason.split(" frame=").next().unwrap()
        );
        let truncated = mismatch(&expected, &expected[..9]);
        assert!(truncated.ends_with("expected_byte=62 actual_byte=end frame=1 frame_offset=1"));
        assert_eq!(runtime_feedback(&truncated), truncated);
        let extra = mismatch(&expected[..4], &expected);
        assert!(extra.ends_with("expected_byte=end actual_byte=03 frame=1 header_offset=0"));
        assert_eq!(runtime_feedback(&extra), extra);
        assert_eq!(
            runtime_feedback(&mismatch(b"abc", b"acSECRET")),
            "bit-for-bit divergence: offset=1 expected_len=3 actual_len=8 expected_byte=62 actual_byte=63"
        );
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
        // Frame `i` answers `i` bytes: 528,896 bytes become 8,407,040 with four times the input.
        let growing = scaled_policy(policy, 528_896, 4).unwrap();
        assert_eq!(growing.max_stdout_bytes, policy.max_stdout_bytes);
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
    fn missing_measurements_score_like_unchanged_ones() {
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
        assert_eq!(score, 27.5);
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
        measured_base.hw.instructions = Some(1000);
        measured_cand.hw.instructions = Some(1000);
        let counted = compute_score_delta(&measured_base, &measured_cand, &Default::default());
        assert_eq!(score, counted);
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
