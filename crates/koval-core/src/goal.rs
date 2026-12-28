#![forbid(unsafe_code)]

//! What a search is for, and what it may not make worse to get there.

use crate::duel::{Duel, rss_differs};
use crate::oracle::{ScoreWeights, Telemetry};
use serde::{Deserialize, Serialize};

/// How much the measures that are not the goal may get worse when nobody says it.
const DEFAULT_WORSE_PCT: f64 = 10.0;
/// No duel can tell a smaller difference in time from noise.
const SMALLEST_TIME_PCT: f64 = 2.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Goal {
    /// A mix of time, memory and size, without limits of its own.
    #[default]
    Balanced,
    Speed,
    Memory,
    Size,
}

impl Goal {
    pub const NAMES: [&'static str; 4] = ["balanced", "speed", "memory", "size"];

    pub fn parse(name: &str) -> Result<Self, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "balanced" => Self::Balanced,
            "speed" | "time" => Self::Speed,
            "memory" | "ram" => Self::Memory,
            "size" => Self::Size,
            _ => {
                return Err(format!(
                    "unknown goal `{name}`, expected one of {}",
                    Self::NAMES.join(", ")
                ));
            }
        })
    }
}

/// Limits in percent. A candidate that breaks one never wins, whatever its score.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    pub slower: Option<f64>,
    pub more_memory: Option<f64>,
    pub larger: Option<f64>,
    /// Least reduction of time, memory or size.
    pub less_time: Option<f64>,
    pub less_memory: Option<f64>,
    pub smaller: Option<f64>,
}

/// What the user asked for, before it becomes weights and limits.
#[derive(Debug, Clone, Copy, Default)]
pub struct Request {
    pub goal: Goal,
    pub max_slower: Option<f64>,
    pub max_more_memory: Option<f64>,
    pub max_larger: Option<f64>,
    pub min_gain: Option<f64>,
}

impl Request {
    pub fn weights(self) -> Result<ScoreWeights, String> {
        let given = [
            self.max_slower,
            self.max_more_memory,
            self.max_larger,
            self.min_gain,
        ];
        if given.iter().flatten().any(|p| !p.is_finite() || *p < 0.0) {
            return Err("limits are percentages from 0 up".into());
        }
        if self.min_gain.is_some_and(|gain| gain >= 100.0) {
            return Err("a gain of 100% or more is not possible".into());
        }
        let limit = |own: Goal, given: Option<f64>| {
            let implied = self.goal != Goal::Balanced && self.goal != own;
            given.or(implied.then_some(DEFAULT_WORSE_PCT))
        };
        let gain = |own: Goal| self.min_gain.filter(|_| self.goal == own);
        let limits = Limits {
            slower: limit(Goal::Speed, self.max_slower),
            more_memory: limit(Goal::Memory, self.max_more_memory),
            larger: limit(Goal::Size, self.max_larger),
            less_time: gain(Goal::Speed),
            less_memory: gain(Goal::Memory),
            smaller: gain(Goal::Size),
        };
        let only = |own: Goal| if self.goal == own { 100.0 } else { 0.0 };
        Ok(match self.goal {
            Goal::Balanced if self.min_gain.is_some() => {
                return Err("a least gain needs a goal: speed, memory or size".into());
            }
            Goal::Balanced => ScoreWeights {
                limits,
                ..Default::default()
            },
            _ => ScoreWeights {
                latency: only(Goal::Speed),
                memory: only(Goal::Memory),
                cpu_cycles: 0.0,
                binary_size: only(Goal::Size),
                limits,
            },
        })
    }
}

fn reduction(before: u64, after: u64) -> f64 {
    // Multiplied first, so that a round percentage comes out exact.
    (before as f64 - after as f64) * 100.0 / before as f64
}

impl Limits {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn allows_time(&self, duel: &Duel) -> bool {
        self.broken_time(duel).is_none()
    }

    fn broken_time(&self, duel: &Duel) -> Option<String> {
        let longest = 100.0 / duel.speedup.low.max(f64::MIN_POSITIVE);
        if let Some(limit) = self.slower
            && longest - 100.0 > limit.max(SMALLEST_TIME_PCT)
        {
            return Some(format!(
                "it is not proven to be at most {limit}% slower ({duel})"
            ));
        }
        if let Some(least) = self.less_time
            && 100.0 - longest < least
        {
            return Some(format!(
                "it is not proven to take {least}% less time ({duel})"
            ));
        }
        None
    }

    /// Why a measured candidate breaks a limit, if it does. Time counts with the end of the interval
    /// that is worse for the candidate, so a limit is only met when the duel proves it.
    pub fn broken(&self, base: &Telemetry, cand: &Telemetry, duel: &Duel) -> Option<String> {
        if let Some(reason) = self.broken_time(duel) {
            return Some(reason);
        }
        let (before, after) = (base.hw.peak_rss_kb, cand.hw.peak_rss_kb);
        if self.more_memory.is_some() || self.less_memory.is_some() {
            if before == 0 || after == 0 {
                return Some("its memory could not be measured".into());
            }
            let less = reduction(before, after);
            if self
                .more_memory
                .is_some_and(|limit| -less > limit && rss_differs(before, after))
            {
                return Some(format!("it uses {:.1}% more memory", -less));
            }
            if let Some(least) = self.less_memory {
                if less < least {
                    return Some(format!("it uses {less:.1}% less memory, not enough"));
                }
                if least > 0.0 && !rss_differs(before, after) {
                    return Some(format!(
                        "it uses {less:.1}% less memory, which can be noise"
                    ));
                }
            }
        }
        let (before, after) = (base.binary_bytes, cand.binary_bytes);
        if before > 0 {
            let less = reduction(before, after);
            if self.larger.is_some_and(|limit| -less > limit) {
                return Some(format!("it is {:.1}% larger", -less));
            }
            if self.smaller.is_some_and(|least| less < least) {
                return Some(format!("it is {less:.1}% smaller, not enough"));
            }
        }
        None
    }
}

impl ScoreWeights {
    /// The goal in words, for a model that writes candidates. Nothing for the usual mix.
    pub fn describe(&self) -> Option<String> {
        let mut parts = Vec::new();
        for (weight, name) in [
            (self.latency, "time"),
            (self.memory, "peak memory"),
            (self.binary_size, "binary size"),
        ] {
            if weight >= 100.0 {
                parts.push(format!("only {name} counts"));
            }
        }
        let l = &self.limits;
        for (limit, text) in [
            (l.slower, "at most {}% slower"),
            (l.more_memory, "at most {}% more memory"),
            (l.larger, "at most {}% larger"),
            (l.less_time, "at least {}% less time"),
            (l.less_memory, "at least {}% less memory"),
            (l.smaller, "at least {}% smaller"),
        ] {
            if let Some(limit) = limit {
                parts.push(text.replace("{}", &limit.to_string()));
            }
        }
        (!parts.is_empty()).then(|| parts.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duel::{
        DuelDetails, Interval, Sides, Spread, Verdict, proven_score, verdict, with_duel_memory,
    };

    fn telemetry(rss: u64, bytes: u64) -> Telemetry {
        let mut t = Telemetry {
            min_ms: 100.0,
            median_ms: 100.0,
            p95_ms: 100.0,
            stddev_ms: 0.0,
            jitter_pct: 0.0,
            binary_bytes: bytes,
            warning_count: 0,
            rss_regression_warning: None,
            hw: Default::default(),
        };
        t.hw.peak_rss_kb = rss;
        t
    }

    fn duel(low: f64, median: f64, high: f64) -> Duel {
        let speedup = Interval { median, low, high };
        Duel {
            seed: 0,
            rounds: 9,
            verdict: verdict(&speedup),
            speedup,
            compute_speedup: None,
        }
    }

    #[test]
    fn a_limit_of_memory_uses_the_sizes_that_the_duel_measured() {
        let kb = |kb| Spread::of(vec![kb; 3]).unwrap();
        let mut details = DuelDetails {
            decided_by: String::new(),
            scale: 1,
            baseline_ms: 1.0,
            candidate_ms: 1.0,
            peak_memory_kb: Some(Sides {
                baseline: kb(4096),
                candidate: kb(4608),
            }),
            held_out_examples: 0,
            heap_requests: None,
            limit_broken: None,
        };
        let weights = ScoreWeights {
            limits: Limits {
                more_memory: Some(10.0),
                ..Default::default()
            },
            ..Default::default()
        };
        let limits = &weights.limits;
        // The search used a smaller input, where 12.5% more would be inside the noise.
        let search = telemetry(2048, 1000);
        let (base, cand) = with_duel_memory(&search, &search, &details, &weights);
        let broken = limits.broken(&base, &cand, &duel(1.1, 1.2, 1.3));
        assert!(broken.unwrap().contains("12.5% more memory"));

        // The figures of the search prove nothing about the new inputs.
        details.peak_memory_kb = None;
        let (base, cand) = with_duel_memory(&search, &search, &details, &weights);
        let broken = limits.broken(&base, &cand, &duel(1.1, 1.2, 1.3));
        assert!(broken.unwrap().contains("could not be measured"));
        let (base, _) = with_duel_memory(&search, &search, &details, &ScoreWeights::default());
        assert_eq!(base.hw.peak_rss_kb, 2048);
    }

    #[test]
    fn memory_wins_only_within_the_limits_that_were_asked_for() {
        let weights = Request {
            goal: Goal::Memory,
            max_slower: Some(5.0),
            min_gain: Some(30.0),
            ..Default::default()
        }
        .weights()
        .unwrap();
        let base = telemetry(10_000, 1000);
        let score =
            |rss, bytes, duel: &Duel| proven_score(&base, &telemetry(rss, bytes), duel, &weights);
        let a_bit_slower = duel(0.96, 0.97, 0.975);
        assert_eq!(a_bit_slower.verdict, Verdict::Slower);
        assert!(score(6_000, 1000, &a_bit_slower) > 0.0);
        assert!(
            score(6_000, 1000, &duel(0.90, 0.97, 1.02)) < 0.0,
            "not proven"
        );
        assert!(score(8_000, 1000, &a_bit_slower) < 0.0, "too little gain");
        assert!(score(6_000, 1200, &a_bit_slower) < 0.0, "too large");
        assert!(score(0, 1000, &a_bit_slower) < 0.0, "not measured");

        assert_eq!(reduction(100_000, 90_000), 10.0);
        let limits = Limits {
            less_memory: Some(2.0),
            ..Default::default()
        };
        let reason = limits.broken(&base, &telemetry(9_700, 1000), &a_bit_slower);
        assert!(reason.unwrap().contains("noise"));
        let clear = limits.broken(&base, &telemetry(9_000, 1000), &a_bit_slower);
        assert_eq!(clear, None);
    }

    #[test]
    fn without_a_goal_nothing_changes() {
        let weights = Request::default().weights().unwrap();
        assert!(weights.limits.is_empty() && weights.describe().is_none());
        let (base, cand) = (telemetry(10_000, 1000), telemetry(20_000, 1000));
        let duel = duel(1.9, 2.0, 2.1);
        assert_eq!(
            proven_score(&base, &cand, &duel, &weights),
            proven_score(&base, &cand, &duel, &ScoreWeights::default())
        );
        // Reports from before the limits can still be read.
        let old = r#"{"latency":45.0,"memory":35.0,"cpu_cycles":10.0,"binary_size":10.0}"#;
        assert!(
            serde_json::from_str::<ScoreWeights>(old)
                .unwrap()
                .limits
                .is_empty()
        );
    }

    #[test]
    fn impossible_requests_are_refused() {
        let ask = |goal, gain, slower| {
            Request {
                goal,
                min_gain: gain,
                max_slower: slower,
                ..Default::default()
            }
            .weights()
        };
        assert!(ask(Goal::Balanced, Some(5.0), None).is_err());
        assert!(ask(Goal::Size, Some(100.0), None).is_err());
        assert!(ask(Goal::Size, None, Some(-1.0)).is_err());
        assert!(ask(Goal::Size, None, Some(f64::NAN)).is_err());
        assert!(Goal::parse("sped").unwrap_err().contains("speed"));
    }
}
