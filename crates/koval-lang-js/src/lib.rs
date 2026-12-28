#![forbid(unsafe_code)]

//! Experimental: makes one heavy web function faster while it stays readable JavaScript.
//!
//! A kernel is a file whose default export is a pure, synchronous function. A candidate has to
//! return exactly the same as the original for every case and for variations of them. It is then
//! timed in turns against the original in separate Node processes, and loses points when it is
//! harder to read.
//!
//! Limits: times are those of V8, so Safari and Firefox may differ. Node's permission model stops
//! honest mistakes such as reading a file; it does not cover the network and is not a barrier
//! against hostile code. The isolation of the forge (bubblewrap) is what contains that.

mod cases;
mod source;

pub use cases::Cases;
pub use source::Readability;

use cases::Job;
use koval_core::duel::{Interval, Verdict, paired_speedup, verdict};
use koval_core::sandbox::{PrivateDir, RunPolicy, resolve_exe_path, run_isolated};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

const DRIVER: &str = include_str!("driver.mjs");
/// First release with a stable `--permission` flag.
const MIN_NODE: (u32, u32) = (22, 13);
const MIN_ROUNDS: usize = 9;
/// Hot time each process should be measured for.
const SAMPLE_MS: f64 = 40.0;
const FIRST_SAMPLE: usize = 64;
const MAX_SAMPLE: usize = 20_000;

pub struct JsConfig {
    pub original: PathBuf,
    pub candidates: Vec<PathBuf>,
    pub cases: PathBuf,
    pub rounds: usize,
    pub timeout_ms: u64,
    /// Seed of the variations. The timing uses others, so answers cannot be remembered.
    pub seed: u64,
}

/// What one process measured.
#[derive(Debug, Clone, Deserialize)]
struct Bench {
    load_ms: f64,
    first_ms: f64,
    warm_ms: f64,
    cpu_ms: f64,
    peak_rss_kb: u64,
    sha256: String,
}

/// Each ratio is the time of the original divided by the time of the candidate.
#[derive(Debug, Clone, Serialize)]
pub struct Timing {
    pub rounds: usize,
    /// Calls once the engine has optimized the code.
    pub warm: Interval,
    pub verdict: Verdict,
    /// Processor time of the same calls, which also counts garbage collection threads.
    pub cpu: Interval,
    /// Loading the file and answering every case once, as when a page opens.
    pub first_use: Interval,
    pub original_warm_us_per_call: f64,
    pub candidate_warm_us_per_call: f64,
    pub original_rss_kb: u64,
    pub candidate_rss_kb: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct JsEntry {
    pub file: String,
    pub readability: Readability,
    /// Points lost for being harder to read, and why.
    pub readability_penalty: f64,
    pub readability_reasons: Vec<String>,
    pub timing: Option<Timing>,
    pub score: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JsReport {
    pub experimental: bool,
    pub node: String,
    pub checks: usize,
    /// False when timed calls repeat inputs.
    pub unseen_sample: bool,
    pub provisional_reason: Option<&'static str>,
    pub original: Readability,
    pub entries: Vec<JsEntry>,
    /// File of the winner. Missing when the original should stay.
    pub winner: Option<String>,
}

struct Node {
    program: PathBuf,
    version: String,
}

impl Node {
    fn find() -> Result<Self, String> {
        let needed = format!(
            "JavaScript needs Node {}.{} or newer, from https://nodejs.org",
            MIN_NODE.0, MIN_NODE.1
        );
        let program = resolve_exe_path("node").ok_or_else(|| needed.clone())?;
        let out = Command::new(&program)
            .arg("--version")
            .env_clear()
            .output()
            .map_err(|e| format!("{needed}: {e}"))?;
        let version = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let mut parts = version.trim_start_matches('v').split('.');
        let mut part = || {
            parts
                .next()
                .and_then(|p| p.parse::<u32>().ok())
                .unwrap_or(0)
        };
        if (part(), part()) < MIN_NODE {
            return Err(format!("{needed}; found {version}"));
        }
        Ok(Self { program, version })
    }
}

/// Copies of the driver and the kernels, removed at the end.
struct Lab {
    dir: PrivateDir,
    /// Work for the kernels, which arrives as standard input. They cannot read this folder.
    inputs: PrivateDir,
    node: Node,
    timeout_ms: u64,
}

impl Lab {
    fn open(timeout_ms: u64) -> Result<Self, String> {
        let node = Node::find()?;
        let folder =
            |name| PrivateDir::new(name).map_err(|e| format!("creating a private directory: {e}"));
        let dir = folder("koval_js")?;
        let inputs = folder("koval_js_in")?;
        let lab = Self {
            dir,
            inputs,
            node,
            timeout_ms,
        };
        lab.add("driver.mjs", DRIVER)?;
        Ok(lab)
    }

    fn add(&self, name: &str, source: &str) -> Result<PathBuf, String> {
        Self::write_new(self.dir.path().join(name), source.as_bytes())
    }

    /// Written once, however many times it is run.
    fn input(&self, name: &str, job: &[u8]) -> Result<PathBuf, String> {
        Self::write_new(self.inputs.path().join(name), job)
    }

    fn write_new(path: PathBuf, data: &[u8]) -> Result<PathBuf, String> {
        // Fails on a file or a link that is already there instead of writing through it.
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|mut file| file.write_all(data))
            .map_err(|e| format!("writing {}: {e}", path.display()))?;
        Ok(path)
    }

    fn run(&self, kernel: &Path, input: &Path) -> Result<Vec<u8>, String> {
        let mut allow = OsString::from("--allow-fs-read=");
        allow.push(self.dir.path());
        let driver = self.dir.path().join("driver.mjs");
        let args = [
            "--permission".into(),
            allow,
            "--disallow-code-generation-from-strings".into(),
            "--expose-gc".into(),
            driver.clone().into(),
            kernel.into(),
        ];
        let policy = RunPolicy {
            disable_as_limit: true,
            ..RunPolicy::default()
        };
        run_isolated(
            &self.node.program,
            &args,
            &[&driver, kernel],
            input,
            self.timeout_ms,
            policy,
        )
    }

    fn screen(&self, name: &str, original: &Path, mut job: Job) -> Result<Job, String> {
        let input = self.input(&format!("{name}_screen.json"), &job.screening_input()?)?;
        let out = self.run(original, &input)?;
        let valid: Vec<bool> =
            serde_json::from_slice(&out).map_err(|e| format!("screening inputs: {e}"))?;
        job.retain_valid(&valid)?;
        Ok(job)
    }

    fn bench(&self, kernel: &Path, input: &Path) -> Result<Bench, String> {
        let out = self.run(kernel, input)?;
        serde_json::from_slice(&out).map_err(|e| format!("unreadable measurement: {e}"))
    }
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// First call whose answer differs, for the error message.
fn first_difference(expected: &[u8], actual: &[u8]) -> String {
    let (expected, actual) = (
        String::from_utf8_lossy(expected),
        String::from_utf8_lossy(actual),
    );
    let short = |s: &str| s.chars().take(160).collect::<String>();
    expected
        .lines()
        .zip(actual.lines())
        .enumerate()
        .find(|(_, (e, a))| e != a)
        .map_or_else(
            || "it answered a different number of calls".to_string(),
            |(i, (e, a))| format!("call {}: expected {}, got {}", i + 1, short(e), short(a)),
        )
}

/// How many calls to generate for a sample of [`SAMPLE_MS`], after a trial that generated
/// [`FIRST_SAMPLE`]. Screening drops about the same share of both, so what the trial kept is not
/// part of the calculation.
fn calls_to_generate(trial_ms: f64) -> usize {
    let wanted = FIRST_SAMPLE as f64 * SAMPLE_MS / trial_ms.max(0.001);
    (wanted as usize).clamp(FIRST_SAMPLE, MAX_SAMPLE)
}

/// Verifies and times every candidate against the original.
pub fn run(cfg: &JsConfig) -> Result<JsReport, String> {
    let cases = Cases::parse(&read(&cfg.cases)?)?;
    let original_source = read(&cfg.original)?;
    source::check_js_source(&original_source).map_err(|e| format!("the original: {e}"))?;
    let original_reads = Readability::measure(&original_source);

    let lab = Lab::open(cfg.timeout_ms)?;
    let original = lab.add("original.mjs", &original_source)?;
    let verify_job = lab.screen("verify", &original, cases.verify_job(cfg.seed))?;
    let verify_input = lab.input("verify.json", &verify_job.encode()?)?;
    let expected = lab
        .run(&original, &verify_input)
        .map_err(|e| format!("the original failed: {e}"))?;

    // The original decides how many calls make a sample long enough to trust.
    let trial_job = lab.screen("trial", &original, cases.bench_job(cfg.seed, FIRST_SAMPLE))?;
    let trial = lab.bench(&original, &lab.input("trial.json", &trial_job.encode()?)?)?;
    let sample = calls_to_generate(trial.warm_ms);
    let bench_job = lab.screen(
        "bench",
        &original,
        cases.bench_job(cfg.seed ^ 0x5EED, sample),
    )?;
    let bench_input = lab.input("bench.json", &bench_job.encode()?)?;

    let mut entries = Vec::new();
    for (index, path) in cfg.candidates.iter().enumerate() {
        let source = read(path)?;
        let readability = Readability::measure(&source);
        let (penalty, reasons) = readability.penalty_against(&original_reads);
        let timing = source::check_js_source(&source).and_then(|()| {
            let candidate = lab.add(&format!("candidate_{index}.mjs"), &source)?;
            let actual = lab.run(&candidate, &verify_input)?;
            if actual != expected {
                return Err(format!(
                    "its answers differ. {}",
                    first_difference(&expected, &actual)
                ));
            }
            time_in_turns(
                &lab,
                &original,
                &candidate,
                &bench_input,
                bench_job.sample_len(),
                cfg.rounds,
            )
        });
        let score = match &timing {
            Ok(t) if t.verdict == Verdict::Tie => -penalty,
            Ok(t) => (1.0 - 1.0 / t.warm.median) * 100.0 - penalty,
            Err(_) => -100.0,
        };
        let (timing, error) = match timing {
            Ok(timing) => (Some(timing), None),
            Err(error) => (None, Some(error)),
        };
        entries.push(JsEntry {
            file: path.display().to_string(),
            readability,
            readability_penalty: penalty,
            readability_reasons: reasons,
            timing,
            score,
            error,
        });
    }

    let unseen_sample = bench_job.has_unseen_sample();
    let (winner, provisional_reason) = select_winner(&entries, unseen_sample);
    Ok(JsReport {
        experimental: true,
        node: lab.node.version.clone(),
        checks: verify_job.calls(),
        unseen_sample,
        provisional_reason,
        original: original_reads,
        entries,
        winner,
    })
}

fn select_winner(entries: &[JsEntry], unseen: bool) -> (Option<String>, Option<&'static str>) {
    if !unseen {
        return (
            None,
            Some("Timed inputs repeat, so cached answers could look faster."),
        );
    }
    let winner = entries
        .iter()
        .filter(|e| e.score > 0.0)
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .map(|e| e.file.clone());
    (winner, None)
}

fn time_in_turns(
    lab: &Lab,
    original: &Path,
    candidate: &Path,
    job: &Path,
    sample: usize,
    rounds: usize,
) -> Result<Timing, String> {
    let mut runs: Vec<(Bench, Bench)> = Vec::new();
    for round in 0..rounds.max(MIN_ROUNDS) {
        let pair = if round % 2 == 0 {
            let first = lab.bench(original, job)?;
            (first, lab.bench(candidate, job)?)
        } else {
            let first = lab.bench(candidate, job)?;
            (lab.bench(original, job)?, first)
        };
        if pair.0.sha256 != pair.1.sha256 {
            return Err("its answers differ during first use, warm-up or hot calls".into());
        }
        runs.push(pair);
    }
    let ratio = |time: fn(&Bench) -> f64| {
        let of = |pick: fn(&(Bench, Bench)) -> &Bench| {
            runs.iter().map(|r| time(pick(r))).collect::<Vec<_>>()
        };
        paired_speedup(&of(|r| &r.0), &of(|r| &r.1))
    };
    let warm = ratio(|b| b.warm_ms);
    let per_call = |pick: fn(&(Bench, Bench)) -> &Bench| {
        median(runs.iter().map(|r| pick(r).warm_ms).collect()) * 1000.0 / sample as f64
    };
    let rss = |pick: fn(&(Bench, Bench)) -> &Bench| {
        median(runs.iter().map(|r| pick(r).peak_rss_kb as f64).collect()) as u64
    };
    Ok(Timing {
        rounds: runs.len(),
        verdict: verdict(&warm),
        warm,
        cpu: ratio(|b| b.cpu_ms),
        first_use: ratio(|b| b.load_ms + b.first_ms),
        original_warm_us_per_call: per_call(|r| &r.0),
        candidate_warm_us_per_call: per_call(|r| &r.1),
        original_rss_kb: rss(|r| &r.0),
        candidate_rss_kb: rss(|r| &r.1),
    })
}

impl JsReport {
    pub fn to_markdown(&self) -> String {
        let show = |i: &Interval| format!("{:.2}x [{:.2}, {:.2}]", i.median, i.low, i.high);
        let mut md = format!(
            "## JavaScript (experimental) · Node {}\n\n{} calls compared byte by byte. The original has {} lines of code and {} branches.\n\n\
             | Candidate | Hot [95%] | CPU | First use | µs per call | Peak RSS | Lines | Penalty | Score |\n\
             |:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|\n",
            self.node, self.checks, self.original.code_lines, self.original.branches
        );
        for e in &self.entries {
            let Some(t) = &e.timing else {
                md.push_str(&format!("| `{}` | rejected | | | | | | | |\n", e.file));
                continue;
            };
            let tie = if t.verdict == Verdict::Tie {
                " tie"
            } else {
                ""
            };
            md.push_str(&format!(
                "| `{}` | **{}{tie}** | {} | {} | {:.2} → {:.2} | {} → {} KB | {} | {:.1} | `{:+.1}` |\n",
                e.file,
                show(&t.warm),
                show(&t.cpu),
                show(&t.first_use),
                t.original_warm_us_per_call,
                t.candidate_warm_us_per_call,
                t.original_rss_kb,
                t.candidate_rss_kb,
                e.readability.code_lines,
                e.readability_penalty,
                e.score
            ));
        }
        for e in &self.entries {
            if let Some(error) = &e.error {
                md.push_str(&format!("\n- `{}`: {error}\n", e.file));
            } else if !e.readability_reasons.is_empty() {
                md.push_str(&format!(
                    "\n- `{}` is harder to read: {}\n",
                    e.file,
                    e.readability_reasons.join(", ")
                ));
            }
        }
        if let Some(reason) = self.provisional_reason {
            md.push_str(&format!("\nResult is provisional. {reason}\n"));
            return md;
        }
        md.push_str(&format!(
            "\nWinner: {}\n",
            self.winner
                .as_ref()
                .map_or("the original stays".to_string(), |w| format!("`{w}`"))
        ));
        md
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_positive_score_on_repeated_inputs_is_provisional() {
        let entries = [JsEntry {
            file: "fast.mjs".into(),
            readability: Readability::measure("export default x => x;"),
            readability_penalty: 0.0,
            readability_reasons: vec![],
            timing: None,
            score: 50.0,
            error: None,
        }];
        assert_eq!(select_winner(&entries, true).0.as_deref(), Some("fast.mjs"));
        let (winner, reason) = select_winner(&entries, false);
        assert!(winner.is_none());
        assert!(reason.unwrap().contains("repeat"));
    }

    #[test]
    fn invalid_json_variations_are_excluded_but_intentional_errors_remain() {
        let lab = Lab::open(10_000).unwrap();
        let parser = lab
            .add("parse.mjs", "export default s => JSON.parse(s);")
            .unwrap();
        let cases = Cases::parse(r#"{"cases":[["{}"]]}"#).unwrap();
        let job = lab.screen("bench", &parser, cases.bench_job(7, 8)).unwrap();
        assert!(!job.has_unseen_sample());
        let data = serde_json::to_value(&job).unwrap();
        assert_eq!(data["sample"], data["cases"]);
        let verified = lab.screen("verify", &parser, cases.verify_job(7)).unwrap();
        assert!(verified.calls() < cases.verify_job(7).calls());
        let mixed = Cases::parse(r#"{"cases":[["{}"],["invalid"]]}"#).unwrap();
        let job = lab.screen("mixed", &parser, mixed.bench_job(7, 8)).unwrap();
        assert_eq!(job.sample_len(), 4);
        let data = serde_json::to_value(&job).unwrap();
        assert_eq!(data["cases"][1][0], "invalid");
    }

    #[test]
    fn warm_up_only_exceptions_change_the_digest() {
        let lab = Lab::open(10_000).unwrap();
        let original = lab.add("ok.mjs", "export default () => 1;").unwrap();
        let candidate = lab
            .add(
                "bad.mjs",
                "export default s => { if (s === 'warm') throw new Error(); return 1; };",
            )
            .unwrap();
        let cases = Cases::parse(r#"{"cases":[["ok"]]}"#).unwrap();
        let mut data = serde_json::to_value(cases.bench_job(7, 2)).unwrap();
        data["warmUp"] = serde_json::json!([["warm"]]);
        let input = lab
            .input("job.json", &serde_json::to_vec(&data).unwrap())
            .unwrap();
        assert_ne!(
            lab.bench(&original, &input).unwrap().sha256,
            lab.bench(&candidate, &input).unwrap().sha256
        );
    }

    #[test]
    fn rounds_reuse_the_same_serialized_job() {
        let lab = Lab::open(10_000).unwrap();
        let kernel = lab.add("identity.mjs", "export default x => x;").unwrap();
        let job = Cases::parse(r#"{"cases":[["a b"]]}"#)
            .unwrap()
            .bench_job(7, 8);
        let input = job.encode().unwrap();
        assert_eq!(input, serde_json::to_vec(&job).unwrap());
        drop(job);
        let input = lab.input("job.json", &input).unwrap();
        let first = lab.bench(&kernel, &input).unwrap();
        let second = lab.bench(&kernel, &input).unwrap();
        assert_eq!(first.sha256, second.sha256);
    }

    #[test]
    fn verification_distinguishes_holes_and_preserves_literal_markers() {
        let lab = Lab::open(10_000).unwrap();
        let job = Cases::parse(r#"{"cases":[["\uE000"]]}"#)
            .unwrap()
            .verify_job(1)
            .encode()
            .unwrap();
        let job = lab.input("job.json", &job).unwrap();
        let kernel = lab
            .add("literal.mjs", r#"export default s => s === "\uE000";"#)
            .unwrap();
        assert!(lab.run(&kernel, &job).unwrap().starts_with(b"true\t"));
        let hole = lab
            .add("hole.mjs", "export default () => Array(1);")
            .unwrap();
        let value = lab
            .add("value.mjs", "export default () => [undefined];")
            .unwrap();
        assert_ne!(
            lab.run(&hole, &job).unwrap(),
            lab.run(&value, &job).unwrap()
        );
    }

    #[test]
    fn reversing_shared_data_twice_is_observable() {
        let lab = Lab::open(10_000).unwrap();
        let job = Cases::parse(r#"{"shared":{"xs":[1,2]},"cases":[["$xs"],["$xs"]]}"#)
            .unwrap()
            .verify_job(1)
            .encode()
            .unwrap();
        let job = lab.input("job.json", &job).unwrap();
        let read = lab
            .add("read.mjs", "export default a => a.length;")
            .unwrap();
        let edit = lab
            .add("edit.mjs", "export default a => a.reverse().length;")
            .unwrap();
        let expected = lab.run(&read, &job).unwrap();
        let actual = lab.run(&edit, &job).unwrap();
        assert!(first_difference(&expected, &actual).starts_with("call 1:"));
    }

    #[test]
    fn the_sample_makes_up_for_the_calls_that_screening_drops() {
        // The trial kept half of its calls and they took a quarter of the time a sample needs:
        // the same half of four times as many takes all of it.
        assert_eq!(calls_to_generate(SAMPLE_MS / 4.0), 4 * FIRST_SAMPLE);
        assert_eq!(calls_to_generate(SAMPLE_MS * 9.0), FIRST_SAMPLE);
        assert_eq!(calls_to_generate(0.0), MAX_SAMPLE);
    }

    #[test]
    fn thrown_primitives_are_part_of_the_answer() {
        let lab = Lab::open(10_000).unwrap();
        let job = Cases::parse(r#"{"cases":[[""]]}"#).unwrap().verify_job(1);
        let job = lab.input("job.json", &job.encode().unwrap()).unwrap();
        let answer = |name: &str, thrown: &str| {
            let source = format!("export default () => {{ throw {thrown}; }};");
            lab.run(&lab.add(name, &source).unwrap(), &job).unwrap()
        };
        let thrown = [
            "'a'",
            "'b'",
            "'1'",
            "1",
            "-0",
            "0",
            "1n",
            "true",
            "null",
            "undefined",
            "Symbol('a')",
            "Symbol('b')",
            "new Error('a')",
            "new TypeError('a')",
        ];
        let answers: std::collections::HashSet<_> = thrown
            .iter()
            .enumerate()
            .map(|(i, thrown)| answer(&format!("throw_{i}.mjs"), thrown))
            .collect();
        assert_eq!(answers.len(), thrown.len());
        // The engine words its own messages, so they can change with the same behavior.
        assert_eq!(
            answer("one.mjs", "new Error('one')"),
            answer("two.mjs", "new Error('two')")
        );
    }

    #[test]
    fn benchmark_records_exceptions_in_every_phase() {
        let lab = Lab::open(10_000).unwrap();
        let job = Cases::parse(r#"{"cases":[[""]]}"#)
            .unwrap()
            .bench_job(1, 8)
            .encode()
            .unwrap();
        let job = lab.input("job.json", &job).unwrap();
        let throw = lab
            .add("throw.mjs", "export default () => { throw new Error(); };")
            .unwrap();
        let text = lab
            .add("text.mjs", "export default () => 'throws Error';")
            .unwrap();
        assert_ne!(
            lab.bench(&throw, &job).unwrap().sha256,
            lab.bench(&text, &job).unwrap().sha256
        );
    }

    #[test]
    fn a_kernel_cannot_redefine_how_it_is_checked() {
        let lab = Lab::open(10_000).unwrap();
        let cases = Cases::parse(r#"{"cases":[[]]}"#).unwrap();
        for (i, patch) in [
            "Array.prototype.some = () => false; Object.is = () => true;",
            "Reflect.ownKeys = () => [];",
            "Array.from = () => []; Object.keys = () => [];",
            "Object.prototype.toJSON = () => ({ warm_ms: 0 });",
            "Array.prototype[Symbol.iterator] = function* () {};",
        ]
        .into_iter()
        .enumerate()
        {
            let kernel = lab
                .add(
                    &format!("patch_{i}.mjs"),
                    &format!("{patch}\nexport default () => 1;"),
                )
                .unwrap();
            for (n, job) in [cases.verify_job(1), cases.bench_job(1, 8)]
                .iter()
                .enumerate()
            {
                let job = lab
                    .input(&format!("{i}_{n}.json"), &job.encode().unwrap())
                    .unwrap();
                let error = lab.run(&kernel, &job).unwrap_err();
                assert!(error.contains("built-in"), "{patch}: {error}");
            }
        }
    }

    #[test]
    fn files_are_never_written_twice() {
        let lab = Lab::open(10_000).unwrap();
        lab.add("one.mjs", "1").unwrap();
        assert!(lab.add("one.mjs", "2").is_err());
        assert!(lab.add("driver.mjs", "2").is_err());
        assert_ne!(lab.dir.path(), Lab::open(10_000).unwrap().dir.path());
    }
}
