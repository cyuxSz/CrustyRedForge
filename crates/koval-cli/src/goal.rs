//! The options that say what a comparison is for.

use koval_core::goal::{Goal, Request};
use koval_core::oracle::ScoreWeights;

#[derive(clap::Args)]
pub struct GoalOptions {
    /// What to improve: `balanced`, `speed`, `memory` or `size`. With the last three, the other measures may get at most 10% worse unless a limit says otherwise
    #[arg(long, default_value = "balanced", value_parser = Goal::parse)]
    goal: Goal,
    /// Most time a winner may add, in percent
    #[arg(long, value_name = "PERCENT")]
    max_slower: Option<f64>,
    /// Most memory a winner may add, in percent
    #[arg(long, value_name = "PERCENT")]
    max_more_memory: Option<f64>,
    /// Most size a winner may add, in percent
    #[arg(long, value_name = "PERCENT")]
    max_larger: Option<f64>,
    /// Least reduction of the goal a winner needs, in percent. For example `--goal memory --min-gain 30 --max-slower 5`
    #[arg(long, value_name = "PERCENT")]
    min_gain: Option<f64>,
}

impl GoalOptions {
    pub fn weights(&self) -> Result<ScoreWeights, String> {
        Request {
            goal: self.goal,
            max_slower: self.max_slower,
            max_more_memory: self.max_more_memory,
            max_larger: self.max_larger,
            min_gain: self.min_gain,
        }
        .weights()
    }
}
