//! `koval budget`: a mark of what a program needs, and a check against it.

use crate::program::CaseOptions;
use koval_core::budget::{
    Budget, DEFAULT_LARGER_PCT, DEFAULT_MORE_MEMORY_PCT, Mark, mark_is_outside,
};
use koval_core::defaults;
use koval_core::program::Case;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Options {
    /// The program to measure
    #[arg(long)]
    program: PathBuf,
    /// File with the mark. Keep it with the code
    #[arg(long, default_value = "koval-mark.json")]
    mark: PathBuf,
    /// Save what the program needs now as the new mark, instead of checking it
    #[arg(long)]
    save: bool,
    /// With --save, also forget the first mark. Without it small increases still add up
    #[arg(long, requires = "save")]
    restart: bool,
    /// Most size it may add to the mark, in percent
    #[arg(long, value_name = "PERCENT", default_value_t = DEFAULT_LARGER_PCT)]
    max_larger: f64,
    /// Most memory it may add to the mark, in percent
    #[arg(long, value_name = "PERCENT", default_value_t = DEFAULT_MORE_MEMORY_PCT)]
    max_more_memory: f64,
    /// Most time it may add to the mark, in percent. Only on the same machine: without this, time is shown and does not count
    #[arg(long, value_name = "PERCENT")]
    max_slower: Option<f64>,
    /// Times the program is timed, at least 6
    #[arg(long, default_value_t = defaults::PROGRAM_ROUNDS)]
    rounds: usize,
    #[command(flatten)]
    case: CaseOptions,
    /// Print the full result as JSON instead of a summary
    #[arg(long)]
    json: bool,
}

pub fn run(options: Options) -> Result<(), String> {
    // A missing mark is known at once, before measuring anything.
    let old = if options.save {
        None
    } else {
        Some(Mark::load(&options.mark)?)
    };
    let case = Case::from(options.case);
    mark_is_outside(&options.mark, &case)?;
    eprintln!("Measuring the size, the memory and the time of the program");
    let mut now = Mark::take(&options.program, &case, options.rounds)?;
    let show = |json: serde_json::Result<String>, summary: String| {
        println!("{}", if options.json { json? } else { summary });
        Ok::<(), serde_json::Error>(())
    };
    let Some(old) = old else {
        now.save(&options.mark, options.restart)?;
        return show(serde_json::to_string_pretty(&now), now.summary()).map_err(|e| e.to_string());
    };
    let budget = Budget {
        larger: options.max_larger,
        more_memory: options.max_more_memory,
        slower: options.max_slower,
    };
    let report = old.check(now, &budget)?;
    show(serde_json::to_string_pretty(&report), report.summary()).map_err(|e| e.to_string())?;
    if report.exceeded.is_empty() {
        Ok(())
    } else {
        Err(format!("over the budget: {}", report.exceeded.join("; ")))
    }
}
