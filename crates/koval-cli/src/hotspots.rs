//! `koval hotspots`: what is worth improving in a program.

use crate::program::CaseOptions;
use koval_core::hotspots::find_hotspots;
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Options {
    /// The program to look at. Build it with optimizations and with symbols
    #[arg(long)]
    program: PathBuf,
    /// How many functions to show for each measure
    #[arg(long, default_value_t = 10)]
    top: usize,
    #[command(flatten)]
    case: CaseOptions,
    /// Print the full result as JSON instead of a summary
    #[arg(long)]
    json: bool,
}

pub fn run(options: Options) -> Result<(), String> {
    let start = Instant::now();
    let case = options.case.into();
    let report = find_hotspots(&options.program, &case, options.top, |step| {
        eprintln!("[{:.1} s] {step}", start.elapsed().as_secs_f64());
    })?;
    if options.json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{json}");
    } else {
        println!("{}", report.summary());
    }
    Ok(())
}
