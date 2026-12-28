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

/// With fewer runs the 95th percentile is just the slowest one.
pub(crate) const MIN_RUNS_FOR_P95: usize = 20;
/// Fewest pairs that still give an interval worth reading.
const MIN_ROUNDS: usize = 9;
/// How much larger the big input is, to tell startup from work.
const LARGE_SCALE: usize = 4;
/// Longest run of the big input when the caller asks for more than [`LARGE_SCALE`].
const LARGE_RUN_MS: f64 = 2000.0;
/// Memory is measured this many times on each side.
pub(crate) const MEMORY_ROUNDS: usize = 3;
/// Above this the startup of a process no longer matters and one size is enough.
const LONG_RUN_MS: f64 = 250.0;
/// Speed differences below this are not worth a rewrite even when they are real.
const MIN_EFFECT: f64 = 0.02;
/// Peak RSS moves between identical runs, by this part of it in a large program.
const RSS_NOISE: f64 = 0.05;
/// A small program moves more. Sixty runs of one that needs 2 MB went from 1884 to 2244 KB, and the
/// middle of three runs differed by up to 224 KB from the middle of other three.
const RSS_NOISE_KB: f64 = 256.0;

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

/// Smallest, middle and largest of several measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spread {
    pub median: u64,
    pub low: u64,
    pub high: u64,
}

impl Spread {
    pub(crate) fn of(mut values: Vec<u64>) -> Option<Self> {
        values.sort_unstable();
        Some(Self {
            low: *values.first()?,
            median: values[values.len() / 2],
            high: *values.last()?,
        })
    }
}

/// The same figure for the original and the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sides<T> {
    pub baseline: T,
    pub candidate: T,
}

/// What a duel measured besides its verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuelDetails {
    /// What the verdict compares. The time without startup is only informative.
    pub decided_by: String,
    /// How many times larger than one pass over the inputs the timed run was.
    pub scale: usize,
    /// Median times of the runs that decided.
    pub baseline_ms: f64,
    pub candidate_ms: f64,
    /// Peak memory in KB on one pass over the inputs.
    pub peak_memory_kb: Option<Sides<Spread>>,
    /// User examples the search never saw. Zero when there were too few to set some apart.
    pub held_out_examples: usize,
    /// Memory requests, when they can be counted. They explain a result and do not score.
    #[serde(default)]
    pub heap_requests: Option<Sides<u64>>,
    /// The limit of the goal this candidate breaks, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_broken: Option<String>,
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
pub(crate) fn median_interval(mut ratios: Vec<f64>) -> Interval {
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
pub(crate) fn median(sorted: &[f64]) -> f64 {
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
pub(crate) struct Paired {
    pub baseline: Vec<f64>,
    pub candidate: Vec<f64>,
}

impl Paired {
    pub(crate) fn speedup(&self) -> Interval {
        paired_speedup(&self.baseline, &self.candidate)
    }

    pub(crate) fn medians(&self) -> (f64, f64) {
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
    language: Language,
    corpus: Corpus,
    rounds: usize,
}

/// Size of the big input, as close to the requested one as time allows.
fn large_scale(requested: usize, small_ms: f64, timeout_ms: u64) -> Option<usize> {
    let limit = timeout_ms as f64;
    let room = (limit.min(LARGE_RUN_MS) / small_ms.max(0.001)) as usize;
    let scale = requested.clamp(LARGE_SCALE, room.max(LARGE_SCALE));
    (small_ms < LONG_RUN_MS && small_ms * (scale as f64) < limit).then_some(scale)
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
        Self::prepare_scaled(baseline_bin, language, cfg, rounds, timeout_ms, LARGE_SCALE)
    }

    /// Like [`Self::prepare`], timing an input `scale` times larger if there is time for it.
    pub fn prepare_scaled(
        baseline_bin: &Path,
        language: Language,
        cfg: &CorpusConfig,
        rounds: usize,
        timeout_ms: u64,
        scale: usize,
    ) -> Result<Self, String> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        Self::build(
            baseline_bin,
            language,
            cfg,
            rounds,
            timeout_ms,
            scale,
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
        Self::build(
            baseline_bin,
            language,
            cfg,
            rounds,
            timeout_ms,
            LARGE_SCALE,
            seed,
        )
    }

    fn build(
        baseline_bin: &Path,
        language: Language,
        cfg: &CorpusConfig,
        rounds: usize,
        timeout_ms: u64,
        scale: usize,
        seed: u64,
    ) -> Result<Self, String> {
        let corpus = Corpus::for_duel(cfg, seed, scale)?;
        let mut oracle =
            BaselineOracle::establish(baseline_bin, None, language, 0, &corpus, 0, 1, timeout_ms)?;
        if let Some(scale) = large_scale(scale, oracle.baseline_telemetry.median_ms, timeout_ms) {
            oracle.prepare_large_duel(&corpus, scale)?;
        }
        Ok(Self {
            oracle,
            language,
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
        self.duel_with_details(checked_bin, release_bin, language, strict)
            .map(|(duel, _)| duel)
    }

    pub fn duel_with_details(
        &self,
        checked_bin: &Path,
        release_bin: &Path,
        language: Language,
        strict: bool,
    ) -> Result<(Duel, DuelDetails), String> {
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
        let scale = self.oracle.bench_scale;
        let two_sizes = scale > 1
            && warm_up < LONG_RUN_MS
            && warm_up * (scale as f64) < self.oracle.timeout_ms as f64;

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

        let decisive = if two_sizes { &large } else { &small };
        let speedup = decisive.speedup();
        let (baseline_ms, candidate_ms) = decisive.medians();
        let details = DuelDetails {
            decided_by: "whole_process_time".into(),
            scale: if two_sizes { scale } else { 1 },
            baseline_ms,
            candidate_ms,
            peak_memory_kb: self.compare_memory(release_bin, language),
            held_out_examples: self.corpus.held_out,
            heap_requests: None,
            limit_broken: None,
        };
        let duel = Duel {
            seed: self.corpus.seed,
            rounds: self.rounds,
            verdict: verdict(&speedup),
            speedup,
            compute_speedup: match verdict(&speedup) {
                Verdict::Tie => None,
                _ if two_sizes => compute_speedup(&small, &large),
                _ => Some(speedup.median),
            },
        };
        Ok((duel, details))
    }

    fn compare_memory(&self, release_bin: &Path, language: Language) -> Option<Sides<Spread>> {
        let (mut baseline, mut candidate) = (Vec::new(), Vec::new());
        for _ in 0..MEMORY_ROUNDS {
            baseline.push(self.oracle.peak_memory_kb(&self.oracle.binary_path, None)?);
            candidate.push(self.oracle.peak_memory_kb(release_bin, Some(language))?);
        }
        Some(Sides {
            baseline: Spread::of(baseline)?,
            candidate: Spread::of(candidate)?,
        })
    }

    /// Slow, so only worth it for the program that won.
    pub fn heap_requests(&self, release_bin: &Path, language: Language) -> Option<Sides<u64>> {
        let candidate = self.oracle.heap_requests(release_bin, language)?;
        let baseline = self
            .oracle
            .heap_requests(&self.oracle.binary_path, self.language)?;
        Some(Sides {
            baseline,
            candidate,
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
        self.settle_with_details(
            report,
            checked_bin,
            release_bin,
            language,
            strict,
            baseline,
            weights,
        )
        .map(|(duel, _)| duel)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn settle_with_details(
        &self,
        report: &mut EvalReport,
        checked_bin: &Path,
        release_bin: &Path,
        language: Language,
        strict: bool,
        baseline: &Telemetry,
        weights: &ScoreWeights,
    ) -> Option<(Duel, DuelDetails)> {
        let telemetry = report.telemetry.as_ref()?;
        match self.duel_with_details(checked_bin, release_bin, language, strict) {
            Ok((duel, mut details)) => {
                let (base, cand) = with_duel_memory(baseline, telemetry, &details, weights);
                details.limit_broken = weights.limits.broken(&base, &cand, &duel);
                report.score_delta = proven_score(&base, &cand, &duel, weights);
                Some((duel, details))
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

/// Both programs with the memory their duel measured several times, instead of the single
/// measurement of the search. The inputs differ, so neither side can keep the old figure: what is
/// noise depends on the real size of the change. When the duel could not measure it, the figure of
/// the search stays unless the decision depends on memory: that needs proof on the new inputs.
pub fn with_duel_memory(
    baseline: &Telemetry,
    candidate: &Telemetry,
    details: &DuelDetails,
    weights: &ScoreWeights,
) -> (Telemetry, Telemetry) {
    let (mut base, mut cand) = (baseline.clone(), candidate.clone());
    if let Some(memory) = &details.peak_memory_kb {
        base.hw.peak_rss_kb = memory.baseline.median;
        cand.hw.peak_rss_kb = memory.candidate.median;
    } else if weights.memory >= 100.0
        || weights.limits.more_memory.is_some()
        || weights.limits.less_memory.is_some()
    {
        base.hw.peak_rss_kb = 0;
        cand.hw.peak_rss_kb = 0;
    }
    (base, cand)
}

/// Score that only counts differences larger than the noise. An unchanged program scores zero, and
/// one that breaks a limit scores below it.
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
    let score =
        compute_score_delta_with_quality(baseline, &counted, weights, candidate.warning_count);
    if weights.limits.broken(baseline, candidate, duel).is_some() {
        return score.min(0.0) - 1.0;
    }
    score
}

/// Whether peak memory changed by more than two runs of one program differ.
pub fn rss_differs(base: u64, cand: u64) -> bool {
    base == 0 || base.abs_diff(cand) as f64 > (base as f64 * RSS_NOISE).max(RSS_NOISE_KB)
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
        assert_eq!(large_scale(LARGE_SCALE, 99.0, 400), Some(4));
        assert_eq!(large_scale(LARGE_SCALE, 101.0, 400), None);
        assert_eq!(large_scale(LARGE_SCALE, LONG_RUN_MS, 5000), None);
    }

    #[test]
    fn duels_use_the_requested_scale_when_it_fits() {
        assert_eq!(large_scale(1, 10.0, 5000), Some(4));
        assert_eq!(large_scale(100, 10.0, 5000), Some(100));
        assert_eq!(large_scale(100, 50.0, 5000), Some(40));
    }

    #[test]
    fn one_odd_memory_reading_does_not_decide() {
        let spread = Spread::of(vec![9000, 1500, 1510]).unwrap();
        assert_eq!((spread.low, spread.median, spread.high), (1500, 1510, 9000));
        assert!(Spread::of(vec![]).is_none());
    }

    #[test]
    fn a_small_program_needs_a_larger_change_of_memory() {
        // Measured with two copies of the same program.
        assert!(!rss_differs(2020, 2244) && !rss_differs(2204, 2076));
        assert!(rss_differs(2340, 1872) && rss_differs(1000, 2000));
        assert!(!rss_differs(100_000, 104_000) && rss_differs(100_000, 106_000));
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
