#![forbid(unsafe_code)]

//! Compares two builds of any program: same answers first, then time, memory and size.
//!
//! Unlike a candidate, both programs belong to the user, so they run without the sandbox and may
//! open files, the network or other programs. They still get a clean environment, a deadline and a
//! new folder on every run.

use crate::duel::{
    Duel, MEMORY_ROUNDS, Paired, Sides, Spread, Verdict, proven_score, rss_differs, verdict,
};
use crate::oracle::{ScoreWeights, Telemetry, first_difference};
use crate::picture::{PictureDifference, PictureLimits, check_picture, is_picture};
use crate::profiler::measure_program_peak_kb;
use crate::sandbox::PrivateDir;
use crate::supervisor::{DEFAULT_MAX_STDOUT_BYTES, Limits, StdinSource, run_supervised};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

/// Fewest pairs whose interval holds the median 95% of the time.
const MIN_ROUNDS: usize = 6;
/// The supervisor waits at least this long.
const MIN_TIMEOUT_MS: u64 = 250;
/// A score below this is a worse program. Above it, a few bytes more do not matter.
const WORSE_SCORE: f64 = -0.5;

/// How to run a program: its arguments, its files and what it writes.
#[derive(Debug, Clone, Default)]
pub struct Case {
    pub args: Vec<String>,
    pub stdin: Option<PathBuf>,
    /// Folder whose copy the program starts in. Without it, it starts in an empty one.
    pub files: Option<PathBuf>,
    /// Files the program writes that matter, relative to that folder.
    pub outputs: Vec<PathBuf>,
    /// Variables of this environment the program gets. Their values never reach a report.
    pub pass_env: Vec<String>,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ProgramConfig {
    pub before: PathBuf,
    pub after: PathBuf,
    /// The same for both.
    pub case: Case,
    /// Arguments of a run that only starts, for example `--version`.
    pub startup_args: Vec<String>,
    pub tolerance: Tolerance,
    pub rounds: usize,
    pub weights: ScoreWeights,
}

/// What still counts as the same answer. Nothing but identical bytes by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Tolerance {
    /// Largest difference between two numbers in text: absolute up to 1, relative above.
    pub numbers: Option<f64>,
    /// Largest difference between two bytes, for pictures and other raw data.
    pub bytes: Option<u8>,
    /// For PNG, PPM and PGM pictures, whatever their compression.
    #[serde(default)]
    pub pictures: Option<PictureLimits>,
}

/// Two answers that count as the same.
#[derive(Clone, Copy)]
struct Match {
    identical: bool,
    /// The largest difference between their pictures, when that is what was accepted.
    pictures: Option<PictureDifference>,
}

impl Match {
    fn and(self, other: Self) -> Self {
        let pictures = match (self.pictures, other.pictures) {
            (Some(a), Some(b)) => Some(a.worst(b)),
            (a, b) => a.or(b),
        };
        Self {
            identical: self.identical && other.identical,
            pictures,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timing {
    pub baseline_ms: f64,
    pub candidate_ms: f64,
    /// The comparison, as in any other duel.
    pub duel: Duel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgramReport {
    /// Whether every run of the new program answered like the original.
    pub same_answers: bool,
    /// Whether they were identical, without using the tolerance.
    pub identical: bool,
    /// The largest difference between the pictures of any run, when they were not identical.
    pub picture_difference: Option<PictureDifference>,
    pub tolerance: Tolerance,
    pub failure_reason: Option<String>,
    pub exit_code: i32,
    pub time: Option<Timing>,
    /// The run with the startup arguments. Only its time counts, not what it prints.
    pub startup: Option<Timing>,
    /// Peak memory of the largest process of a run, in KB.
    pub peak_memory_kb: Option<Sides<Spread>>,
    pub binary_bytes: Sides<u64>,
    pub score_delta: f64,
    pub limit_broken: Option<String>,
}

/// A case that was checked, ready to run in other folders.
pub(crate) struct Prepared<'a> {
    pub case: &'a Case,
    pub stdin: Option<PathBuf>,
    pub files: Option<PathBuf>,
    pub env: Vec<(String, OsString)>,
}

impl Case {
    pub(crate) fn prepare(&self) -> Result<Prepared<'_>, String> {
        let inside = |name: &Path| {
            name.components()
                .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
        };
        if let Some(name) = self.outputs.iter().find(|name| !inside(name)) {
            return Err(format!(
                "{} has to be a path inside the folder the program starts in",
                name.display()
            ));
        }
        if self.timeout_ms < MIN_TIMEOUT_MS {
            return Err(format!("the time limit is at least {MIN_TIMEOUT_MS} ms"));
        }
        let absolute = |path: &Option<PathBuf>| {
            path.as_ref()
                .map(std::path::absolute)
                .transpose()
                .map_err(|e| e.to_string())
        };
        Ok(Prepared {
            case: self,
            stdin: absolute(&self.stdin)?,
            files: absolute(&self.files)?,
            env: environment(&self.pass_env)?,
        })
    }
}

impl Prepared<'_> {
    pub(crate) fn invoke<'b>(&'b self, program: &'b Path, args: &'b [String]) -> Invocation<'b> {
        Invocation {
            program,
            args,
            stdin: self.stdin.as_deref(),
            env: &self.env,
            timeout_ms: self.case.timeout_ms,
        }
    }

    pub(crate) fn run(&self, program: &Invocation) -> Result<(Answer, f64), String> {
        run_once(program, self.files.as_deref(), &self.case.outputs)
    }

    pub(crate) fn peak_kb(&self, program: &Invocation, exit_code: i32) -> Option<u64> {
        let dir = fresh_folder(self.files.as_deref()).ok()?;
        measure_program_peak_kb(program, dir.path(), exit_code).map(|(kb, _)| kb)
    }

    /// The same for a run whose answer also counts. `Err` is a wrong answer, `None` no figure.
    fn checked_peak_kb(
        &self,
        program: &Invocation,
        expected: &Answer,
        tolerance: &Tolerance,
    ) -> Result<Option<(u64, Match)>, String> {
        let Ok(dir) = fresh_folder(self.files.as_deref()) else {
            return Ok(None);
        };
        let Some((kb, stdout)) = measure_program_peak_kb(program, dir.path(), expected.exit_code)
        else {
            return Ok(None);
        };
        let answer = Answer {
            exit_code: expected.exit_code,
            parts: answer_parts(stdout, dir.path(), &self.case.outputs)?,
        };
        let found = tolerance.compare(expected, &answer)?;
        Ok(Some((kb, found)))
    }
}

/// Everything a run leaves that the comparison looks at.
pub(crate) struct Answer {
    pub exit_code: i32,
    /// Name and content: what it printed and the files it was asked to write.
    parts: Vec<(String, Vec<u8>)>,
}

/// One program ready to run again and again.
pub(crate) struct Invocation<'a> {
    pub program: &'a Path,
    pub args: &'a [String],
    pub stdin: Option<&'a Path>,
    pub env: &'a [(String, OsString)],
    pub timeout_ms: u64,
}

impl Invocation<'_> {
    pub(crate) fn command(&self, dir: &Path) -> Command {
        let mut cmd = Command::new(self.program);
        cmd.args(self.args);
        self.prepare(&mut cmd, dir);
        cmd
    }

    /// The folder and the environment of the program, for it or for a tool that starts it.
    pub(crate) fn prepare(&self, cmd: &mut Command, dir: &Path) {
        cmd.current_dir(dir)
            .env_clear()
            .envs(self.env.iter().map(|(key, value)| (key, value)));
    }

    pub(crate) fn input(&self) -> Result<StdinSource, String> {
        self.stdin.map_or(Ok(StdinSource::Null), |path| {
            fs::File::open(path)
                .map(|file| StdinSource::Handle(file.into()))
                .map_err(|e| format!("opening {}: {e}", path.display()))
        })
    }
}

/// A clean environment plus what the user chose to pass.
fn environment(pass: &[String]) -> Result<Vec<(String, OsString)>, String> {
    let mut env: Vec<(String, OsString)> = [("LC_ALL", "C"), ("LANG", "C"), ("TZ", "UTC")]
        .map(|(key, value)| (key.to_string(), value.into()))
        .into();
    let temp = std::env::temp_dir().into_os_string();
    if cfg!(windows) {
        env.extend(["TEMP", "TMP"].map(|key| (key.to_string(), temp.clone())));
        env.extend(std::env::var_os("SYSTEMROOT").map(|root| ("SYSTEMROOT".into(), root)));
    }
    for key in pass {
        let value = std::env::var_os(key).ok_or_else(|| format!("{key} is not set here"))?;
        env.retain(|(name, _)| {
            // Only Windows takes both for the same variable.
            name != key && !(cfg!(windows) && name.eq_ignore_ascii_case(key))
        });
        env.push((key.clone(), value));
    }
    Ok(env)
}

fn copy_folder(from: &Path, to: &Path) -> std::io::Result<()> {
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        // A link to a folder is refused by `copy`, so a loop of links cannot fill the disk.
        if entry.file_type()?.is_dir() {
            fs::create_dir(&target)?;
            copy_folder(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

pub(crate) fn fresh_folder(files: Option<&Path>) -> Result<PrivateDir, String> {
    let dir = PrivateDir::new("koval_program").map_err(|e| format!("creating a folder: {e}"))?;
    if let Some(files) = files {
        copy_folder(files, dir.path()).map_err(|e| format!("copying {}: {e}", files.display()))?;
    }
    Ok(dir)
}

fn read_output(dir: &Path, name: &Path) -> Result<Vec<u8>, String> {
    let path = dir.join(name);
    // A program could write through a link, and that file may be from another run.
    let real =
        fs::canonicalize(&path).map_err(|_| format!("it did not write {}", name.display()))?;
    if !fs::canonicalize(dir).is_ok_and(|dir| real.starts_with(dir)) {
        return Err(format!("{} is a link to another folder", name.display()));
    }
    let size = fs::symlink_metadata(&path)
        .ok()
        .filter(fs::Metadata::is_file)
        .ok_or_else(|| format!("it did not write {}", name.display()))?
        .len();
    if size > DEFAULT_MAX_STDOUT_BYTES as u64 {
        return Err(format!("{} is too large to compare", name.display()));
    }
    fs::read(&path).map_err(|e| format!("reading {}: {e}", name.display()))
}

/// What it printed and the files it was asked to write, by name.
fn answer_parts(
    stdout: Vec<u8>,
    dir: &Path,
    outputs: &[PathBuf],
) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut parts = vec![("stdout".to_string(), stdout)];
    for name in outputs {
        parts.push((name.display().to_string(), read_output(dir, name)?));
    }
    Ok(parts)
}

/// Runs once in a new folder. The time leaves out copying the files and reading the outputs.
fn run_once(
    invocation: &Invocation,
    files: Option<&Path>,
    outputs: &[PathBuf],
) -> Result<(Answer, f64), String> {
    let dir = fresh_folder(files)?;
    let limits = Limits {
        end_leftovers: true,
        ..Limits::with_timeout(invocation.timeout_ms)
    };
    let run = run_supervised(
        invocation.command(dir.path()),
        invocation.input()?,
        true,
        &limits,
    )?;
    let exit_code = run.status.code().ok_or("it was ended by a signal")?;
    let parts = answer_parts(run.stdout, dir.path(), outputs)?;
    Ok((Answer { exit_code, parts }, run.elapsed_ms))
}

/// The number `text` starts with and its length.
fn leading_number(text: &str) -> Option<(f64, usize)> {
    let bytes = text.as_bytes();
    let digits = |from: usize| {
        bytes[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut end = usize::from(matches!(bytes.first(), Some(b'-' | b'+')));
    let whole = digits(end);
    end += whole;
    let mut fraction = 0;
    if bytes.get(end) == Some(&b'.') {
        fraction = digits(end + 1);
        if fraction > 0 {
            end += 1 + fraction;
        }
    }
    if whole + fraction == 0 {
        return None;
    }
    if matches!(bytes.get(end), Some(b'e' | b'E')) {
        let sign = usize::from(matches!(bytes.get(end + 1), Some(b'-' | b'+')));
        let exponent = digits(end + 1 + sign);
        if exponent > 0 {
            end += 1 + sign + exponent;
        }
    }
    Some((text[..end].parse().ok()?, end))
}

/// A number as its sign, its digits and the power of ten of the last one. Zero has no digits.
fn decimal(text: &str) -> Option<(bool, Vec<u8>, i64)> {
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: Vec<u8> = whole
        .bytes()
        .chain(fraction.bytes())
        .filter(u8::is_ascii_digit)
        .map(|digit| digit - b'0')
        .skip_while(|&digit| digit == 0)
        .collect();
    let exponent = exponent.parse::<i64>().ok()?;
    let last = exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
    Some((text.starts_with('-'), digits, last))
}

/// How far apart two written numbers are, rounded only at the end: two of them can be the same
/// `f64`. `None` when writing both with the same power of ten would take too many digits.
fn exact_gap(a: &str, b: &str) -> Option<f64> {
    const MOST_ZEROS: u64 = 4096;
    let ((a_negative, mut a, a_last), (b_negative, mut b, b_last)) = (decimal(a)?, decimal(b)?);
    let last = match (a.is_empty(), b.is_empty()) {
        (true, true) => return Some(0.0),
        (true, false) => b_last,
        (false, true) => a_last,
        (false, false) => a_last.min(b_last),
    };
    for (digits, own) in [(&mut a, a_last), (&mut b, b_last)] {
        if !digits.is_empty() {
            let zeros = own.abs_diff(last);
            if zeros > MOST_ZEROS {
                return None;
            }
            digits.resize(digits.len() + zeros as usize, 0);
        }
        digits.reverse();
    }
    let length = a.len().max(b.len());
    a.resize(length, 0);
    b.resize(length, 0);
    let mut gap = Vec::with_capacity(length + 1);
    let mut carry = 0;
    if a_negative == b_negative {
        if a.iter().rev().lt(b.iter().rev()) {
            std::mem::swap(&mut a, &mut b);
        }
        for (x, y) in a.iter().zip(&b) {
            let taken = y + carry;
            carry = u8::from(*x < taken);
            gap.push(b'0' + x + 10 * carry - taken);
        }
    } else {
        for (x, y) in a.iter().zip(&b) {
            let sum = x + y + carry;
            carry = sum / 10;
            gap.push(b'0' + sum % 10);
        }
        gap.push(b'0' + carry);
    }
    if gap.iter().all(|&digit| digit == b'0') {
        return Some(0.0);
    }
    let digits: String = gap.iter().rev().map(|&digit| char::from(digit)).collect();
    let gap = format!("{digits}e{last}").parse::<f64>().ok()?;
    Some(gap.max(f64::MIN_POSITIVE))
}

/// Whether two texts only differ in numbers, and those by no more than `tolerance`.
fn close_text(mut a: &str, mut b: &str, tolerance: f64) -> bool {
    loop {
        match (leading_number(a), leading_number(b)) {
            (Some((x, x_len)), Some((y, y_len))) => {
                let gap = exact_gap(&a[..x_len], &b[..y_len]).unwrap_or((x - y).abs());
                let close = x.is_finite()
                    && y.is_finite()
                    && gap <= tolerance * x.abs().max(y.abs()).max(1.0);
                if !close && a[..x_len] != b[..y_len] {
                    return false;
                }
                (a, b) = (&a[x_len..], &b[y_len..]);
            }
            _ => {
                let (mut rest_a, mut rest_b) = (a.chars(), b.chars());
                match (rest_a.next(), rest_b.next()) {
                    (None, None) => return true,
                    (x, y) if x != y => return false,
                    _ => (a, b) = (rest_a.as_str(), rest_b.as_str()),
                }
            }
        }
    }
}

impl Tolerance {
    fn accepts(&self, expected: &[u8], actual: &[u8]) -> bool {
        let text = |limit| match (std::str::from_utf8(expected), std::str::from_utf8(actual)) {
            (Ok(a), Ok(b)) => close_text(a, b, limit),
            _ => false,
        };
        let raw = |limit| {
            expected.len() == actual.len()
                && expected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| a.abs_diff(*b) <= limit)
        };
        self.numbers.is_some_and(text) || self.bytes.is_some_and(raw)
    }

    /// How close the answers were, or why they are not close enough.
    fn compare(&self, expected: &Answer, actual: &Answer) -> Result<Match, String> {
        if expected.exit_code != actual.exit_code {
            return Err(format!(
                "it ended with code {} instead of {}",
                actual.exit_code, expected.exit_code
            ));
        }
        let mut found = Match {
            identical: true,
            pictures: None,
        };
        for ((name, before), (_, after)) in expected.parts.iter().zip(&actual.parts) {
            if before == after {
                continue;
            }
            found.identical = false;
            // The bytes of a picture can be close when its colors are not.
            let pictures = self
                .pictures
                .filter(|_| is_picture(before) || !self.accepts(before, after));
            if pictures.is_none() && self.accepts(before, after) {
                continue;
            }
            let why = match pictures.map(|limits| limits.compare(before, after)) {
                Some(Ok(gap)) => {
                    found = found.and(Match {
                        identical: false,
                        pictures: Some(gap),
                    });
                    continue;
                }
                Some(Err(why)) => format!(": {why}"),
                None => String::new(),
            };
            return Err(format!(
                "{name} differs from byte {} on ({} and {} bytes long){why}",
                first_difference(before, after),
                before.len(),
                after.len()
            ));
        }
        Ok(found)
    }
}

/// Times both sides one after the other, so that whatever slows the machine down slows both.
fn in_turns<E>(
    rounds: usize,
    mut before: impl FnMut() -> Result<f64, E>,
    mut after: impl FnMut() -> Result<f64, E>,
) -> Result<Timing, E> {
    // The first run of a program also reads it from disk.
    before()?;
    after()?;
    let mut times = Paired::default();
    for round in 0..rounds {
        // Neither program always runs right after the other.
        let (base, cand) = if round % 2 == 0 {
            let base = before()?;
            (base, after()?)
        } else {
            let cand = after()?;
            (before()?, cand)
        };
        times.baseline.push(base);
        times.candidate.push(cand);
    }
    let speedup = times.speedup();
    let (baseline_ms, candidate_ms) = times.medians();
    Ok(Timing {
        baseline_ms,
        candidate_ms,
        duel: Duel {
            seed: 0,
            rounds,
            verdict: verdict(&speedup),
            speedup,
            compute_speedup: None,
        },
    })
}

/// Why a comparison ended early.
enum Stop {
    /// The new program is not a replacement.
    Rejected(String),
    /// Nothing can be compared: the original itself fails or changes its answer.
    Broken(String),
}

struct Comparison<'a> {
    tolerance: Tolerance,
    case: &'a Prepared<'a>,
    before: Invocation<'a>,
    after: Invocation<'a>,
    expected: Answer,
    found: std::cell::Cell<Match>,
}

fn not_repeatable(reason: String) -> Stop {
    Stop::Broken(format!(
        "the original does not repeat its own answer, so nothing can be compared: {reason}"
    ))
}

impl Comparison<'_> {
    fn time_before(&self) -> Result<f64, Stop> {
        let broken = |e: String| Stop::Broken(format!("the original: {e}"));
        let (answer, ms) = self.case.run(&self.before).map_err(broken)?;
        self.tolerance
            .compare(&self.expected, &answer)
            .map_err(not_repeatable)?;
        Ok(ms)
    }

    fn time_after(&self) -> Result<f64, Stop> {
        let (answer, ms) = self.case.run(&self.after).map_err(Stop::Rejected)?;
        let found = self
            .tolerance
            .compare(&self.expected, &answer)
            .map_err(Stop::Rejected)?;
        self.found.set(self.found.get().and(found));
        Ok(ms)
    }

    fn memory(&self) -> Result<Option<Sides<Spread>>, Stop> {
        let peak = |program: &Invocation| {
            self.case
                .checked_peak_kb(program, &self.expected, &self.tolerance)
        };
        let (mut baseline, mut candidate) = (Vec::new(), Vec::new());
        for _ in 0..MEMORY_ROUNDS {
            let before = peak(&self.before).map_err(not_repeatable)?;
            let after = peak(&self.after).map_err(Stop::Rejected)?;
            let (Some((before, _)), Some((after, found))) = (before, after) else {
                return Ok(None);
            };
            self.found.set(self.found.get().and(found));
            baseline.push(before);
            candidate.push(after);
        }
        Ok(Spread::of(baseline)
            .zip(Spread::of(candidate))
            .map(|(baseline, candidate)| Sides {
                baseline,
                candidate,
            }))
    }
}

pub(crate) fn program_path(path: &Path) -> Result<(PathBuf, u64), String> {
    let explain = |e| format!("{}: {e}", path.display());
    let size = fs::metadata(path).map_err(explain)?;
    if !size.is_file() {
        return Err(format!("{} is not a program", path.display()));
    }
    // The runs start in another folder.
    let path = std::path::absolute(path).map_err(explain)?;
    Ok((path, size.len()))
}

fn telemetry(ms: f64, rss_kb: u64, binary_bytes: u64) -> Telemetry {
    let mut telemetry = Telemetry {
        min_ms: ms,
        median_ms: ms,
        p95_ms: ms,
        stddev_ms: 0.0,
        jitter_pct: 0.0,
        binary_bytes,
        warning_count: 0,
        rss_regression_warning: None,
        hw: Default::default(),
    };
    telemetry.hw.peak_rss_kb = rss_kb;
    telemetry
}

/// Compares both programs. `Err` means that the comparison was not possible; a new program that
/// answers something else is a report with its reason.
pub fn compare_programs(
    cfg: &ProgramConfig,
    on_step: impl Fn(&str),
) -> Result<ProgramReport, String> {
    if cfg
        .tolerance
        .numbers
        .is_some_and(|limit| !limit.is_finite() || limit < 0.0)
    {
        return Err("the tolerance is a number from 0 up".into());
    }
    if let Some(limits) = &cfg.tolerance.pictures {
        limits.check()?;
    }
    let (before, before_bytes) = program_path(&cfg.before)?;
    let (after, after_bytes) = program_path(&cfg.after)?;
    let case = cfg.case.prepare()?;

    let mut report = ProgramReport {
        same_answers: false,
        identical: false,
        picture_difference: None,
        tolerance: cfg.tolerance,
        failure_reason: None,
        exit_code: 0,
        time: None,
        startup: None,
        peak_memory_kb: None,
        binary_bytes: Sides {
            baseline: before_bytes,
            candidate: after_bytes,
        },
        score_delta: -100.0,
        limit_broken: None,
    };

    on_step("Recording what the original answers");
    let original = case.invoke(&before, &cfg.case.args);
    let (expected, _) = case
        .run(&original)
        .map_err(|e| format!("the original: {e}"))?;
    if cfg.case.outputs.is_empty() && expected.parts.iter().all(|(_, text)| text.is_empty()) {
        return Err(
            "the original prints nothing and no file it writes was named, so any program would \
             look the same; name one with `--output`"
                .into(),
        );
    }
    if cfg.tolerance.pictures.is_some() {
        for (name, content) in &expected.parts {
            if is_picture(content) {
                check_picture(content).map_err(|e| format!("the original: {name}: {e}"))?;
            }
        }
    }
    report.exit_code = expected.exit_code;
    let comparison = Comparison {
        tolerance: cfg.tolerance,
        case: &case,
        before: original,
        after: case.invoke(&after, &cfg.case.args),
        expected,
        found: std::cell::Cell::new(Match {
            identical: true,
            pictures: None,
        }),
    };

    on_step("Timing both in turns and comparing every answer");
    let rounds = cfg.rounds.max(MIN_ROUNDS);
    let time = match in_turns(
        rounds,
        || comparison.time_before(),
        || comparison.time_after(),
    ) {
        Ok(time) => time,
        Err(Stop::Broken(reason)) => return Err(reason),
        Err(Stop::Rejected(reason)) => {
            report.failure_reason = Some(reason);
            return Ok(report);
        }
    };
    if !cfg.startup_args.is_empty() {
        on_step("Timing how long both take to start");
        let start = |program| {
            let program = case.invoke(program, &cfg.startup_args);
            let files = case.files.as_deref();
            move || run_once(&program, files, &[]).map(|(_, ms)| ms)
        };
        let timing = in_turns(rounds, start(&before), start(&after));
        report.startup = Some(timing.map_err(|e| format!("the startup run: {e}"))?);
    }

    on_step("Measuring peak memory");
    report.peak_memory_kb = match comparison.memory() {
        Ok(memory) => memory,
        Err(Stop::Broken(reason)) => return Err(reason),
        Err(Stop::Rejected(reason)) => {
            report.failure_reason = Some(reason);
            return Ok(report);
        }
    };
    report.same_answers = true;
    let found = comparison.found.get();
    report.identical = found.identical;
    report.picture_difference = found.pictures;
    let (base_kb, cand_kb) = report
        .peak_memory_kb
        .map_or((0, 0), |m| (m.baseline.median, m.candidate.median));
    let base = telemetry(time.baseline_ms, base_kb, before_bytes);
    let cand = telemetry(time.candidate_ms, cand_kb, after_bytes);
    report.score_delta = proven_score(&base, &cand, &time.duel, &cfg.weights);
    report.limit_broken = cfg.weights.limits.broken(&base, &cand, &time.duel);
    let only_memory = cfg.weights.memory > 0.0
        && cfg.weights.latency + cfg.weights.cpu_cycles + cfg.weights.binary_size == 0.0;
    if only_memory && report.peak_memory_kb.is_none() {
        report.limit_broken = Some("its memory could not be measured".into());
    }
    report.time = Some(time);
    Ok(report)
}

impl ProgramReport {
    /// Whether the new program can replace the original under the goal that was asked for.
    pub fn accepted(&self) -> Result<(), String> {
        match (&self.failure_reason, &self.limit_broken) {
            (Some(reason), _) => Err(format!("the new program answers differently: {reason}")),
            (None, Some(reason)) => Err(format!("the new program breaks a limit: {reason}")),
            (None, None) if self.is_worse() => Err(format!(
                "the new program is worse for this goal (score {:+.1})",
                self.score_delta
            )),
            (None, None) => Ok(()),
        }
    }

    fn is_worse(&self) -> bool {
        self.score_delta < WORSE_SCORE
    }

    pub fn summary(&self) -> String {
        if let Some(reason) = &self.failure_reason {
            return format!("Rejected: the new program does not answer the same, {reason}");
        }
        let mut lines = vec![format!(
            "Answers  {}{}",
            if self.identical {
                "identical on every run"
            } else {
                "within the tolerance on every run, not identical"
            },
            if self.exit_code == 0 {
                String::new()
            } else {
                format!(", but both ended with code {}", self.exit_code)
            }
        )];
        lines.extend(self.picture_difference.map(|gap| {
            format!(
                "Pictures up to {:.2} of 255 levels away, {:.4} on average",
                gap.largest, gap.average
            )
        }));
        let timing = |name: &str, timing: &Timing| {
            let word = match timing.duel.verdict {
                Verdict::Faster => " faster",
                Verdict::Slower => " slower",
                // The duel already says it.
                Verdict::Tie => "",
            };
            format!(
                "{name:<9}{:.2} -> {:.2} ms, {}{word}",
                timing.baseline_ms, timing.candidate_ms, timing.duel
            )
        };
        lines.extend(self.time.as_ref().map(|t| timing("Time", t)));
        lines.extend(self.startup.as_ref().map(|t| timing("Startup", t)));
        lines.push(match &self.peak_memory_kb {
            Some(peak) => {
                let (before, after) = (peak.baseline.median, peak.candidate.median);
                let noise = if before != after && !rss_differs(before, after) {
                    ", inside the noise"
                } else {
                    ""
                };
                format!("Memory   {}{noise}", change(before, after, "KB"))
            }
            None => "Memory   could not be measured".into(),
        });
        let size = &self.binary_bytes;
        lines.push(format!(
            "Size     {}",
            change(size.baseline, size.candidate, "bytes")
        ));
        lines.push(format!(
            "Score    {:+.1} (above zero is better than the original)",
            self.score_delta
        ));
        lines.extend(self.limit_broken.as_ref().map(|r| format!("Limit    {r}")));
        lines.join("\n")
    }
}

/// `a -> b KB (-12.3%)`.
pub fn change(before: u64, after: u64, unit: &str) -> String {
    if before == 0 {
        return format!("{before} -> {after} {unit}");
    }
    let percent = (after as f64 / before as f64 - 1.0) * 100.0;
    format!("{before} -> {after} {unit} ({percent:+.1}%)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_shows_both_figures_and_never_divides_by_zero() {
        assert_eq!(change(200, 150, "KB"), "200 -> 150 KB (-25.0%)");
        assert_eq!(change(0, 150, "KB"), "0 -> 150 KB");
    }

    #[test]
    fn numbers_may_move_only_as_much_as_was_declared() {
        let close = |a: &str, b: &str, limit| close_text(a, b, limit);
        assert!(close("x = 1.0001, y=-0.0\n", "x = 1.0002, y=0\n", 0.001));
        assert!(close("1000000", "1000900", 0.001), "relative above 1");
        assert!(!close("0.5", "0.502", 0.001));
        assert!(!close("9007199254740992", "9007199254740993", 0.0));
        assert!(!close("9007199254740992.0", "9007199254740993.0", 1e-20));
        assert!(!close("0.1", "0.10000000000000000001", 0.0) && close("1.50", "15e-1", 0.0));
        assert!(close("-0.4", "0.4", 0.8) && !close("-0.4", "0.4", 0.79));
        let huge = "9".repeat(60);
        assert!(!close(&huge, &format!("{}8", &huge[1..]), 0.0));
        assert!(!close("x = 1.0", "y = 1.0", 0.5));
        assert!(!close("1.0 2.0", "1.0", 0.5));
        assert!(!close("3 é", "3 è", 0.5));
        assert!(!close("inf", "1", 0.5) && close("nan", "nan", 0.0));
        assert!(close("1e999", "1e999", 0.0) && !close("1e999", "1e998", 9.0));
        assert!(close("1.5e-3 1e +", "1.5e-3 1e +", 0.0));
    }

    #[test]
    fn a_tolerance_only_covers_what_it_names() {
        let numbers = Tolerance {
            numbers: Some(0.1),
            ..Default::default()
        };
        let bytes = Tolerance {
            bytes: Some(2),
            ..Default::default()
        };
        assert!(numbers.accepts(b"1.00", b"1.05") && !bytes.accepts(b"1.00", b"1.05"));
        assert!(bytes.accepts(&[200, 10], &[202, 9]) && !numbers.accepts(&[200, 10], &[202, 9]));
        assert!(!bytes.accepts(&[200, 10], &[203, 10]) && !bytes.accepts(&[1], &[1, 1]));
        assert!(!Tolerance::default().accepts(b"1", b"2"));
    }

    #[test]
    fn the_limits_of_a_picture_decide_over_its_bytes() {
        let answer = |level: &[u8]| Answer {
            exit_code: 0,
            parts: vec![("stdout".into(), [b"P5 1 1 1\n", level].concat())],
        };
        let mut tolerance = Tolerance {
            bytes: Some(1),
            ..Default::default()
        };
        let (black, white) = (answer(&[0]), answer(&[1]));
        assert!(tolerance.compare(&black, &white).is_ok());
        tolerance.pictures = Some(PictureLimits::default());
        assert!(tolerance.compare(&black, &white).is_err());
    }

    #[test]
    fn a_worse_program_is_never_accepted() {
        let report = |score_delta| ProgramReport {
            same_answers: true,
            identical: true,
            picture_difference: None,
            tolerance: Tolerance::default(),
            failure_reason: None,
            exit_code: 3,
            time: None,
            startup: None,
            peak_memory_kb: None,
            binary_bytes: Sides {
                baseline: 100,
                candidate: 100,
            },
            score_delta,
            limit_broken: None,
        };
        assert!(report(-40.0).accepted().unwrap_err().contains("worse"));
        assert!(report(0.0).accepted().is_ok() && report(-0.1).accepted().is_ok());
        assert!(report(0.0).summary().contains("both ended with code 3"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_leaves_nothing_behind_and_reads_nothing_outside() {
        let run = |script: String, outputs: &[&str]| {
            let case = Case {
                args: vec!["-c".into(), script],
                outputs: outputs.iter().map(PathBuf::from).collect(),
                timeout_ms: 5_000,
                ..Default::default()
            };
            let prepared = case.prepare().unwrap();
            let program = prepared.invoke(Path::new("/bin/sh"), &case.args);
            prepared.run(&program).map(|(answer, _)| answer)
        };
        let answer = run("/bin/sleep 60 >/dev/null 2>&1 & echo $!".into(), &[]).unwrap();
        let pid = String::from_utf8_lossy(&answer.parts[0].1)
            .trim()
            .to_string();
        let alive = || {
            fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| !stat.contains(") Z"))
        };
        for _ in 0..100 {
            if alive() {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        assert!(!pid.is_empty() && !alive());

        let outside = PrivateDir::new("koval_outside").unwrap();
        fs::write(outside.path().join("data"), "old").unwrap();
        let script = format!("/bin/ln -s '{}' out", outside.path().display());
        let error = run(script, &["out/data"]).err().unwrap();
        assert!(error.contains("link"), "{error}");
        let answer = run("/bin/mkdir out; echo new > out/data".into(), &["out/data"]).unwrap();
        assert_eq!(answer.parts[1].1, b"new\n");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_wrong_answer_while_measuring_memory_counts() {
        use std::os::unix::fs::PermissionsExt;
        if !Path::new("/usr/bin/time").exists() {
            return;
        }
        let dir = PrivateDir::new("koval_memory_run").unwrap();
        let program = |name: &str, text: &str| {
            let path = dir.path().join(name);
            fs::write(&path, format!("#!/bin/sh\n{text}\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            path
        };
        // One run to warm up and the timed ones; the next is the first that measures memory.
        let timed = MIN_ROUNDS + 1;
        let count = dir.path().join("count");
        fs::write(&count, "0\n").unwrap();
        let count = count.display();
        let late = format!(
            "read n < '{count}'; echo $((n + 1)) > '{count}'; [ $n -lt {timed} ] && echo a || echo b"
        );
        let mut cfg = ProgramConfig {
            before: program("before", "echo a"),
            after: program("after", &late),
            case: Case {
                timeout_ms: 5_000,
                ..Default::default()
            },
            ..Default::default()
        };
        let report = compare_programs(&cfg, |_| {}).unwrap();
        assert!(!report.same_answers && report.failure_reason.is_some());

        // An empty file is an answer when it was named.
        cfg.before = program("empty", ": > out");
        cfg.after = cfg.before.clone();
        assert!(compare_programs(&cfg, |_| {}).is_err());
        cfg.case.outputs = vec!["out".into()];
        assert!(compare_programs(&cfg, |_| {}).unwrap().identical);
    }

    #[test]
    fn outputs_stay_inside_the_folder() {
        for name in ["../x", "/etc/passwd", "a/../../x"] {
            let case = Case {
                outputs: vec![name.into()],
                ..Default::default()
            };
            let error = case.prepare().err().expect("outside");
            assert!(error.contains("inside the folder"), "{error}");
        }
    }
}
