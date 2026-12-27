//! `koval program`: two builds of any program.

use crate::goal::GoalOptions;
use koval_core::defaults;
use koval_core::program::{ProgramConfig, Tolerance, compare_programs};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Options {
    /// The program as it is today
    #[arg(long)]
    before: PathBuf,
    /// The version to compare with it
    #[arg(long)]
    after: PathBuf,
    /// File both get as their standard input
    #[arg(long)]
    stdin: Option<PathBuf>,
    /// Folder with the files they need. Every run starts in a new copy of it
    #[arg(long)]
    files: Option<PathBuf>,
    /// File they write that has to be the same, relative to the folder they start in (repeatable)
    #[arg(long = "output")]
    outputs: Vec<PathBuf>,
    /// Argument of a run that only starts, for example `--startup-arg=--version` (repeatable)
    #[arg(long = "startup-arg", allow_hyphen_values = true)]
    startup_args: Vec<String>,
    /// Environment variable they need, by name (repeatable). They get no other
    #[arg(long = "pass-env", value_name = "NAME")]
    pass_env: Vec<String>,
    /// Accept numbers in text that differ by this much: absolute up to 1, relative above
    #[arg(long, value_name = "NUMBER")]
    tolerance: Option<f64>,
    /// Accept bytes that differ by this much, for uncompressed pictures
    #[arg(long, value_name = "NUMBER")]
    byte_tolerance: Option<u8>,
    /// Times each program is timed, at least 6
    #[arg(long, default_value_t = defaults::PROGRAM_ROUNDS)]
    rounds: usize,
    /// Longest a single run may take, in milliseconds
    #[arg(long, default_value_t = defaults::PROGRAM_TIMEOUT_MS)]
    timeout_ms: u64,
    #[command(flatten)]
    goal: GoalOptions,
    /// Print the full result as JSON instead of a summary
    #[arg(long)]
    json: bool,
    /// Arguments of both programs, after `--`
    #[arg(last = true)]
    args: Vec<String>,
}

pub fn run(options: Options) -> Result<(), String> {
    let cfg = ProgramConfig {
        weights: options.goal.weights()?,
        before: options.before,
        after: options.after,
        args: options.args,
        stdin: options.stdin,
        files: options.files,
        outputs: options.outputs,
        startup_args: options.startup_args,
        pass_env: options.pass_env,
        tolerance: Tolerance {
            numbers: options.tolerance,
            bytes: options.byte_tolerance,
        },
        rounds: options.rounds,
        timeout_ms: options.timeout_ms,
    };
    let start = Instant::now();
    let report = compare_programs(&cfg, |step| {
        eprintln!("[{:.1} s] {step}", start.elapsed().as_secs_f64());
    })?;
    if options.json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{json}");
    } else {
        println!("{}", report.summary());
    }
    report.accepted()
}
