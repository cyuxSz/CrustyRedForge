//! `koval evaluate`: one candidate against its original.

use crate::{parse_backend, parse_corpus_profile, parse_security_profile, warn_about_isolation};
use koval_core::adapters::adapter_for;
use koval_core::compiler::{ToolchainStatus, compile_candidate_with_toolchain, lock_workspace};
use koval_core::contract::{Language, SecurityProfile, validate_source};
use koval_core::corpus::{Corpus, CorpusConfig, CorpusProfile};
use koval_core::defaults;
use koval_core::duel::{Duel, DuelDetails, DuelGround, Verdict};
use koval_core::oracle::{BaselineOracle, EvalReport, ScoreWeights, sha256_hex};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(clap::Args)]
pub struct Options {
    /// Source file of the program as it is today
    #[arg(long)]
    baseline: PathBuf,
    /// Source file of the version to compare with it
    #[arg(long)]
    candidate: PathBuf,
    /// Compiler for the candidate, for example `llvm` or `zig-fast`. Each language has its own default
    #[arg(long)]
    backend: Option<String>,
    /// Folder for the builds. Only one run can use it at a time
    #[arg(long, alias = "workspace", default_value = ".koval_eval_tmp")]
    workdir: PathBuf,
    /// Times each program is timed
    #[arg(long, default_value_t = defaults::BENCH_RUNS)]
    bench_runs: usize,
    /// How many times larger than one pass over the inputs each timed run is
    #[arg(long, default_value_t = defaults::BENCH_SCALE)]
    bench_scale: usize,
    /// `strict` forbids unsafe code and checks with sanitizers; `relaxed` allows unsafe code
    #[arg(long, default_value = "strict", value_parser = parse_security_profile)]
    security_profile: SecurityProfile,
    /// Generated inputs: `standard`, `security` or `stress`
    #[arg(long, default_value = "standard", value_parser = parse_corpus_profile)]
    corpus_profile: CorpusProfile,
    /// Folder with your own examples, one input per file
    #[arg(long)]
    corpus_dir: Option<PathBuf>,
    /// Print the full result as JSON instead of a summary
    #[arg(long)]
    json: bool,
}

/// Says on stderr what is happening, so a long comparison never looks stuck.
struct Steps {
    start: Instant,
    done: usize,
}

impl Steps {
    const TOTAL: usize = 5;

    fn next(&mut self, what: &str) {
        self.done += 1;
        eprintln!(
            "[{}/{}] {what} ({:.1} s)",
            self.done,
            Self::TOTAL,
            self.start.elapsed().as_secs_f64()
        );
    }
}

fn read(path: &Path, what: &str) -> Result<String, String> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading {what} {}: {e}", path.display()))
}

pub fn run(options: Options) -> Result<(), String> {
    let Options {
        baseline,
        candidate,
        backend,
        workdir,
        bench_runs,
        bench_scale,
        security_profile,
        corpus_profile,
        corpus_dir,
        json,
    } = options;
    let cand_lang = Language::from_path(&candidate);
    let backend = backend
        .as_deref()
        .map(|s| parse_backend(s, cand_lang))
        .transpose()?;
    warn_about_isolation();
    let corpus_cfg = CorpusConfig {
        custom_corpus_dir: corpus_dir,
        profile: corpus_profile,
        ..Default::default()
    };
    let corpus = Corpus::generate(&corpus_cfg).map_err(|e| format!("corpus error: {e}"))?;
    let base_code = read(&baseline, "baseline")?;
    let cand_code = read(&candidate, "candidate")?;
    let allow_unsafe = security_profile.allow_unsafe_rust();
    validate_source(cand_lang, &cand_code, allow_unsafe)
        .map_err(|reason| format!("candidate rejected before compiling: {reason}"))?;

    let tc = ToolchainStatus::detect();
    let base_lang = Language::from_path(&baseline);
    let base_backend = adapter_for(base_lang).default_backend(&tc);
    let cand_backend = backend.unwrap_or_else(|| adapter_for(cand_lang).default_backend(&tc));

    let _lock = lock_workspace(&workdir)?;
    let mut steps = Steps {
        start: Instant::now(),
        done: 0,
    };
    steps.next("Compiling the original");
    let base_art = compile_candidate_with_toolchain(
        &workdir.join("baseline"),
        "eval_baseline",
        base_lang,
        base_backend,
        &base_code,
        &tc,
        allow_unsafe,
    )
    .map_err(|e| format!("baseline compile failed: {e}"))?;

    steps.next("Recording what the original answers and how long it takes");
    let oracle = BaselineOracle::establish_with_scale(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        base_lang,
        base_art.binary_bytes,
        &corpus,
        1,
        bench_runs,
        defaults::TIMEOUT_MS,
        bench_scale.max(1),
    )
    .map_err(|e| format!("oracle setup failed: {e}"))?;

    steps.next("Compiling the candidate");
    let cand_art = compile_candidate_with_toolchain(
        &workdir.join("candidate"),
        "eval_candidate",
        cand_lang,
        cand_backend,
        &cand_code,
        &tc,
        allow_unsafe,
    )
    .map_err(|e| format!("candidate compile failed: {e}"))?;

    steps.next("Comparing every answer and measuring the candidate");
    let gate1 =
        oracle.verify_gate1_with_policy(cand_art.gate1_binary(), &corpus, cand_lang, !allow_unsafe);
    let mut report = oracle.benchmark_gate2_with_quality(
        &cand_art.binary_path,
        Some(&cand_art.work_dir),
        cand_lang,
        cand_art.binary_bytes,
        &corpus,
        1,
        bench_runs,
        &ScoreWeights::default(),
        gate1,
        cand_art.budget_warnings.clone(),
        cand_art.warning_count,
    );
    // Only the duel uses new inputs and takes turns, so its score replaces the first one.
    let settled = if report.gate1.passed {
        steps.next("Timing both in turns on inputs neither has seen");
        DuelGround::prepare_scaled(
            &base_art.binary_path,
            base_lang,
            &corpus_cfg,
            bench_runs,
            defaults::TIMEOUT_MS,
            bench_scale,
        )?
        .settle_with_details(
            &mut report,
            cand_art.gate1_binary(),
            &cand_art.binary_path,
            cand_lang,
            !allow_unsafe,
            &oracle.baseline_telemetry,
            &ScoreWeights::default(),
        )
    } else {
        None
    };
    if json {
        let (duel, duel_details) = settled.unzip();
        let out = serde_json::json!({
            "duel": duel,
            "duel_details": duel_details,
            "baseline_source_sha256": sha256_hex(base_code.as_bytes()),
            "language": cand_lang.as_str(),
            "backend": cand_backend.as_str(),
            "compiler_used": cand_art.compiler_used,
            "safety_guarantee": cand_art.safety_guarantee,
            "compile_ms": cand_art.compile_ms,
            "baseline_sha256": oracle.expected_sha256,
            "custom_examples": corpus.custom_count,
            "report": report,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "{}",
            summary(
                &report,
                settled.as_ref(),
                corpus.custom_count,
                base_art.binary_bytes,
                cand_art.binary_bytes,
            )
        );
    }
    if !report.gate1.passed {
        return Err(format!(
            "candidate failed verification: {}",
            report
                .gate1
                .failure_reason
                .as_deref()
                .unwrap_or("unknown failure")
        ));
    }
    Ok(())
}

/// `a -> b (-12.3%)`.
fn change(before: u64, after: u64, unit: &str) -> String {
    if before == 0 {
        return format!("{before} -> {after} {unit}");
    }
    let percent = (after as f64 / before as f64 - 1.0) * 100.0;
    format!("{before} -> {after} {unit} ({percent:+.1}%)")
}

fn summary(
    report: &EvalReport,
    settled: Option<&(Duel, DuelDetails)>,
    own_examples: usize,
    base_bytes: u64,
    cand_bytes: u64,
) -> String {
    let gate = &report.gate1;
    if !gate.passed {
        let mut lines =
            vec!["Rejected: the candidate does not do the same as the original".to_string()];
        if let Some(hex) = &gate.shrunk_counterexample_hex {
            lines.push(format!("Smallest input that fails (hex): {hex}"));
        }
        if let Some(sequence) = &gate.shrunk_counterexample_sequence_hex {
            lines.push(format!(
                "Smallest inputs in a row that fail (hex): {}",
                sequence.join(", ")
            ));
        }
        return lines.join("\n");
    }
    let mut lines = vec![format!(
        "Answers  identical on {} inputs ({own_examples} of yours)",
        gate.frames_checked
    )];
    match settled {
        Some((duel, details)) => {
            let word = match duel.verdict {
                Verdict::Faster => " faster",
                Verdict::Slower => " slower",
                // The duel already says it.
                Verdict::Tie => "",
            };
            lines.push(format!(
                "Time     {:.2} -> {:.2} ms, {duel}{word}",
                details.baseline_ms, details.candidate_ms
            ));
            lines.push(match &details.peak_memory_kb {
                Some(peak) => format!(
                    "Memory   {}",
                    change(peak.baseline.median, peak.candidate.median, "KB")
                ),
                None => "Memory   could not be measured".into(),
            });
        }
        None => lines.push("Time     could not be measured".into()),
    }
    lines.push(format!(
        "Size     {}",
        change(base_bytes, cand_bytes, "bytes")
    ));
    lines.push(format!(
        "Score    {:+.1} (above zero is better than the original)",
        report.score_delta
    ));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_shows_both_figures_and_never_divides_by_zero() {
        assert_eq!(change(200, 150, "KB"), "200 -> 150 KB (-25.0%)");
        assert_eq!(change(0, 150, "KB"), "0 -> 150 KB");
    }
}
