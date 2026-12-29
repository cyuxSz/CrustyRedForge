//! `koval program`: two builds of any program.

use crate::goal::GoalOptions;
use koval_core::defaults;
use koval_core::picture::PictureLimits;
use koval_core::program::{Case, ProgramConfig, Tolerance, compare_programs};
use std::path::PathBuf;
use std::time::Instant;

/// How to run a program, the same in every command that runs one.
#[derive(clap::Args)]
pub struct CaseOptions {
    /// File the program gets as its standard input
    #[arg(long)]
    stdin: Option<PathBuf>,
    /// Folder with the files it needs. Every run starts in a new copy of it
    #[arg(long)]
    files: Option<PathBuf>,
    /// File it has to write, relative to the folder it starts in (repeatable). A comparison checks its content
    #[arg(long = "output")]
    outputs: Vec<PathBuf>,
    /// Environment variable it needs, by name (repeatable). It gets no other
    #[arg(long = "pass-env", value_name = "NAME")]
    pass_env: Vec<String>,
    /// Longest a single run may take, in milliseconds
    #[arg(long, default_value_t = defaults::PROGRAM_TIMEOUT_MS)]
    timeout_ms: u64,
    /// Arguments of the program, after `--`
    #[arg(last = true)]
    args: Vec<String>,
}

impl From<CaseOptions> for Case {
    fn from(options: CaseOptions) -> Self {
        Self {
            args: options.args,
            stdin: options.stdin,
            files: options.files,
            outputs: options.outputs,
            pass_env: options.pass_env,
            timeout_ms: options.timeout_ms,
        }
    }
}

#[derive(clap::Args)]
pub struct Options {
    /// The program as it is today
    #[arg(long)]
    before: PathBuf,
    /// The version to compare with it
    #[arg(long)]
    after: PathBuf,
    #[command(flatten)]
    case: CaseOptions,
    /// Argument of a run that only starts, for example `--startup-arg=--version` (repeatable)
    #[arg(long = "startup-arg", allow_hyphen_values = true)]
    startup_args: Vec<String>,
    /// Accept numbers in text that differ by this much: absolute up to 1, relative above
    #[arg(long, value_name = "NUMBER")]
    tolerance: Option<f64>,
    /// Accept bytes that differ by this much, for uncompressed pictures
    #[arg(long, value_name = "NUMBER")]
    byte_tolerance: Option<u8>,
    /// Accept PNG, PPM and PGM pictures whose colors differ by this much, from 0 to 255. With 0 the pixels have to be the same and only the compression may change
    #[arg(long, value_name = "LEVELS")]
    picture_max: Option<f64>,
    /// Also limit the average difference of the pictures
    #[arg(long, value_name = "LEVELS", requires = "picture_max")]
    picture_average: Option<f64>,
    /// Times each program is timed, at least 6
    #[arg(long, default_value_t = defaults::PROGRAM_ROUNDS)]
    rounds: usize,
    #[command(flatten)]
    goal: GoalOptions,
    /// Print the full result as JSON instead of a summary
    #[arg(long)]
    json: bool,
}

pub fn run(options: Options) -> Result<(), String> {
    let cfg = ProgramConfig {
        weights: options.goal.weights()?,
        before: options.before,
        after: options.after,
        case: options.case.into(),
        startup_args: options.startup_args,
        tolerance: Tolerance {
            numbers: options.tolerance,
            bytes: options.byte_tolerance,
            pictures: options.picture_max.map(|largest| PictureLimits {
                largest,
                average: options.picture_average,
            }),
        },
        rounds: options.rounds,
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
