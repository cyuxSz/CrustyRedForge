#![forbid(unsafe_code)]

//! Decides whether a candidate is really better than the original.
//!
//! The search compares many candidates on one fixed corpus and against one early measurement of
//! the baseline, so its favourite may have won by luck. A duel repeats the comparison with inputs
//! the search never saw and runs both programs in turns, so whatever slows the machine down slows
//! both. Differences smaller than the noise count as a tie.

use crate::contract::Language;
use crate::corpus::{Corpus, CorpusConfig, SplitMix64};
use crate::oracle::{
    BaselineOracle, EvalReport, ScoreWeights, Telemetry, compute_score_delta_with_quality,
    sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Fewest pairs that still give an interval worth reading.
const MIN_ROUNDS: usize = 9;
/// How much larger the big input is, to tell startup from work.
const LARGE_SCALE: usize = 4;
/// Above this the startup of a process no longer matters and one size is enough.
const LONG_RUN_MS: f64 = 250.0;
/// Speed differences below this are not worth a rewrite even when they are real.
const MIN_EFFECT: f64 = 0.02;
/// Peak RSS moves by a few pages between identical runs.
const RSS_NOISE: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Faster,
    Slower,
    Tie,
}

/// Median of the paired ratios with an interval that holds it at least 95% of the time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub median: f64,
    pub low: f64,
    pub high: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Duel {
    /// Seed of the inputs used here, to repeat the duel.
    pub seed: u64,
    pub rounds: usize,
    /// Time of the original divided by time of the candidate, whole process included.
    pub speedup: Interval,
    pub verdict: Verdict,
    /// The same ratio without the time each process takes to start. Missing in a tie, and when the
    /// work is too short to tell them apart.
    pub compute_speedup: Option<f64>,
}

/// Speedup of a candidate from times taken in turns, one pair per round.
pub fn paired_speedup(baseline: &[f64], candidate: &[f64]) -> Interval {
    median_interval(
        baseline
            .iter()
            .zip(candidate)
            .map(|(b, c)| b / c.max(f64::EPSILON))
            .collect(),
    )
}

/// Interval of the median from order statistics: it assumes nothing about how times spread.
fn median_interval(mut ratios: Vec<f64>) -> Interval {
    ratios.sort_by(f64::total_cmp);
    let n = ratios.len();
    // Start at the mode to avoid underflow. The central mass is the same for 2m-1 and 2m.
    let mut probability = 1.0;
    for m in 1..=n.div_ceil(2) {
        probability *= 1.0 - 0.5 / m as f64;
    }
    let mut k = n / 2;
    let mut covered = if n % 2 == 1 {
        2.0 * probability
    } else {
        probability
    };
    while covered < 0.95 && k > 0 {
        probability *= k as f64 / (n - k + 1) as f64;
        covered += 2.0 * probability;
        k -= 1;
    }
    let skip = k.saturating_sub(1);
    Interval {
        median: median(&ratios),
        low: ratios[skip],
        high: ratios[n - 1 - skip],
    }
}

/// Median of an already sorted, non-empty slice.
fn median(sorted: &[f64]) -> f64 {
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

/// Whether the whole interval is on one side of a tie.
pub fn verdict(speedup: &Interval) -> Verdict {
    if speedup.low > 1.0 + MIN_EFFECT {
        Verdict::Faster
    } else if speedup.high < 1.0 - MIN_EFFECT {
        Verdict::Slower
    } else {
        Verdict::Tie
    }
}

/// Times of both programs on one input, in the order they were paired.
#[derive(Default)]
struct Paired {
    baseline: Vec<f64>,
    candidate: Vec<f64>,
}

impl Paired {
    fn speedup(&self) -> Interval {
        paired_speedup(&self.baseline, &self.candidate)
    }

    fn medians(&self) -> (f64, f64) {
        let of = |times: &[f64]| {
            let mut sorted = times.to_vec();
            sorted.sort_by(f64::total_cmp);
            median(&sorted)
        };
        (of(&self.baseline), of(&self.candidate))
    }
}

fn compute_speedup(small: &Paired, large: &Paired) -> Option<f64> {
    let (base_small, cand_small) = small.medians();
    let (base_large, cand_large) = large.medians();
    let (base_work, cand_work) = (base_large - base_small, cand_large - cand_small);
    let measurable = base_work > base_large * 0.1 && cand_work > cand_large * 0.1;
    measurable.then_some(base_work / cand_work)
}

/// The original program and its expected answers on inputs nobody optimized for.
pub struct DuelGround {
    oracle: BaselineOracle,
    corpus: Corpus,
    rounds: usize,
}

fn fits_large_run(small_ms: f64, timeout_ms: u64) -> bool {
    small_ms < LONG_RUN_MS && small_ms * (LARGE_SCALE as f64) < timeout_ms as f64
}

impl DuelGround {
    /// Prepares fresh inputs with the shape of `cfg` and a seed taken from the clock.
    pub fn prepare(
        baseline_bin: &Path,
        language: Language,
        cfg: &CorpusConfig,
        rounds: usize,
        timeout_ms: u64,
    ) -> Result<Self, String> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        Self::prepare_with_seed(
            baseline_bin,
            language,
            cfg,
            rounds,
            timeout_ms,
            SplitMix64::new(now ^ cfg.seed).next_u64(),
        )
    }

    pub fn prepare_with_seed(
        baseline_bin: &Path,
        language: Language,
        cfg: &CorpusConfig,
        rounds: usize,
        timeout_ms: u64,
        seed: u64,
    ) -> Result<Self, String> {
        let corpus = Corpus::generate(&CorpusConfig {
            seed,
            ..cfg.clone()
        })?;
        let mut oracle =
            BaselineOracle::establish(baseline_bin, None, language, 0, &corpus, 0, 1, timeout_ms)?;
        if fits_large_run(oracle.baseline_telemetry.median_ms, timeout_ms) {
            oracle.prepare_large_duel(&corpus, LARGE_SCALE)?;
        }
        Ok(Self {
            oracle,
            corpus,
            rounds: rounds.max(MIN_ROUNDS),
        })
    }

    /// Checks the candidate on the fresh inputs and then times it against the original in turns.
    ///
    /// `checked_bin` is the build used for verification (with sanitizers where the language has
    /// them) and `release_bin` the one that would be shipped.
    pub fn duel(
        &self,
        checked_bin: &Path,
        release_bin: &Path,
        language: Language,
        strict: bool,
    ) -> Result<Duel, String> {
        let gate =
            self.oracle
                .verify_gate1_with_policy(checked_bin, &self.corpus, language, strict);
        if !gate.passed {
            return Err(format!(
                "failed on inputs the search had not seen (seed {}): {}{}",
                self.corpus.seed,
                gate.failure_reason.unwrap_or_default(),
                gate.shrunk_counterexample_hex
                    .map(|hex| format!(", smallest input {hex}"))
                    .unwrap_or_default()
            ));
        }

        let mut small = Paired::default();
        let mut large = Paired::default();
        let original = |big| self.oracle.time_side(&self.oracle.binary_path, None, big);
        let candidate = |big| self.oracle.time_side(release_bin, Some(language), big);
        let warm_up = original(false)?;
        candidate(false)?;
        let two_sizes =
            self.oracle.bench_scale > 1 && fits_large_run(warm_up, self.oracle.timeout_ms);

        for round in 0..self.rounds {
            for big in [false, true] {
                if big && !two_sizes {
                    continue;
                }
                // Neither program always runs right after the other.
                let (base, cand) = if round % 2 == 0 {
                    let base = original(big)?;
                    (base, candidate(big)?)
                } else {
                    let cand = candidate(big)?;
                    (original(big)?, cand)
                };
                let times = if big { &mut large } else { &mut small };
                times.baseline.push(base);
                times.candidate.push(cand);
            }
        }

        let speedup = if two_sizes { &large } else { &small }.speedup();
        Ok(Duel {
            seed: self.corpus.seed,
            rounds: self.rounds,
            verdict: verdict(&speedup),
            speedup,
            compute_speedup: match verdict(&speedup) {
                Verdict::Tie => None,
                _ if two_sizes => compute_speedup(&small, &large),
                _ => Some(speedup.median),
            },
        })
    }
}

impl DuelGround {
    /// Duels a candidate that passed the search and rewrites its report with the outcome: a proven
    /// score, or a rejection if it fails on the fresh inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn settle(
        &self,
        report: &mut EvalReport,
        checked_bin: &Path,
        release_bin: &Path,
        language: Language,
        strict: bool,
        baseline: &Telemetry,
        weights: &ScoreWeights,
    ) -> Option<Duel> {
        let telemetry = report.telemetry.as_ref()?;
        match self.duel(checked_bin, release_bin, language, strict) {
            Ok(duel) => {
                report.score_delta = proven_score(baseline, telemetry, &duel, weights);
                Some(duel)
            }
            Err(reason) => {
                report.gate1.passed = false;
                report.gate1.failure_reason = Some(reason);
                report.score_delta = -100.0;
                None
            }
        }
    }
}

/// Score that only counts differences larger than the noise. An unchanged program scores zero.
pub fn proven_score(
    baseline: &Telemetry,
    candidate: &Telemetry,
    duel: &Duel,
    weights: &ScoreWeights,
) -> f64 {
    let mut counted = candidate.clone();
    counted.median_ms = match duel.verdict {
        Verdict::Tie => baseline.median_ms,
        _ => baseline.median_ms / duel.speedup.median,
    };
    if !rss_differs(baseline.hw.peak_rss_kb, candidate.hw.peak_rss_kb) {
        counted.hw.peak_rss_kb = baseline.hw.peak_rss_kb;
    }
    compute_score_delta_with_quality(baseline, &counted, weights, candidate.warning_count)
}

/// Whether peak memory changed by more than two runs of one program differ.
pub fn rss_differs(base: u64, cand: u64) -> bool {
    base == 0 || base.abs_diff(cand) as f64 > base as f64 * RSS_NOISE
}

impl std::fmt::Display for Duel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Interval { median, low, high } = self.speedup;
        write!(f, "{median:.2}x [{low:.2}, {high:.2}]")?;
        if self.verdict == Verdict::Tie {
            f.write_str(" tie")?;
        }
        Ok(())
    }
}

impl BaselineOracle {
    /// Runs one side of a duel once, checks its answer and returns how long it took: the original
    /// without `language`, else a candidate.
    ///
    /// Both sides go through here on purpose. Whatever this program does after a run leaves the
    /// next one with cold caches, so checking only the candidate made it look 6% faster than an
    /// identical original, which always ran right after the check.
    fn time_side(&self, bin: &Path, language: Option<Language>, big: bool) -> Result<f64, String> {
        let run = self.run_paired(bin, language, big)?;
        let expected = if big {
            self.expected_bench_digest()
        } else {
            &self.expected_sha256
        };
        if sha256_hex(&run.stdout) == expected {
            Ok(run.elapsed_ms)
        } else if language.is_some() {
            Err("the release build answered differently on inputs the search had not seen".into())
        } else {
            Err("the original answered differently to the same input".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interval_leaves_out_one_outlier_on_each_side() {
        let ratios = vec![1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 9.0];
        let interval = median_interval(ratios);
        assert_eq!(interval.median, 1.4);
        assert_eq!((interval.low, interval.high), (1.1, 1.7));
    }

    #[test]
    fn large_samples_keep_both_binomial_tails() {
        let interval = median_interval((0..1100).map(f64::from).collect());
        assert_eq!(interval.median, 549.5);
        assert_eq!((interval.low, interval.high), (517.0, 582.0));
    }

    #[test]
    fn a_noisy_draw_is_a_tie_and_a_steady_gain_is_not() {
        let noisy = median_interval(vec![0.9, 1.3, 0.95, 1.2, 1.1, 0.98, 1.05, 1.15, 0.97]);
        assert_eq!(verdict(&noisy), Verdict::Tie);
        let steady = median_interval(vec![1.2, 1.21, 1.19, 1.22, 1.2, 1.18, 1.23, 1.2, 1.21]);
        assert_eq!(verdict(&steady), Verdict::Faster);
        let tiny = median_interval(vec![1.01; 9]);
        assert_eq!(verdict(&tiny), Verdict::Tie);
    }

    #[test]
    fn large_duels_need_time_for_all_four_repetitions() {
        assert!(fits_large_run(99.0, 400));
        assert!(!fits_large_run(101.0, 400));
        assert!(!fits_large_run(LONG_RUN_MS, 5000));
    }

    #[test]
    fn startup_is_taken_out_of_the_comparison() {
        // Both start in different times and work at the same speed.
        let small = Paired {
            baseline: vec![6.0; 9],
            candidate: vec![3.0; 9],
        };
        let large = Paired {
            baseline: vec![12.0; 9],
            candidate: vec![9.0; 9],
        };
        assert!(large.speedup().median > 1.3);
        assert_eq!(compute_speedup(&small, &large), Some(1.0));
    }
}
