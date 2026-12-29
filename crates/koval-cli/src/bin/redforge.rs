//! The old name of the command: runs the `koval` installed next to it with the same arguments.
//! Scripts written for it read the JSON that `evaluate` used to print, so it still asks for it.
#![forbid(unsafe_code)]

use std::process::{Command, exit};

fn main() {
    let name = format!("koval{}", std::env::consts::EXE_SUFFIX);
    let program = match std::env::current_exe() {
        Ok(path) => path.with_file_name(&name),
        Err(_) => name.into(),
    };
    eprintln!("note: `redforge` is now `koval`; this name keeps working");
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    let asks = |name: &str| args.iter().any(|arg| arg == name);
    if args.first().is_some_and(|arg| arg == "evaluate") && !asks("--json") {
        args.insert(1, "--json".into());
    }
    let mut command = Command::new(&program);
    command.args(args);
    // Taking its place keeps the process that a script may signal.
    #[cfg(unix)]
    let started = Err(std::os::unix::process::CommandExt::exec(&mut command));
    #[cfg(not(unix))]
    let started = command.status();
    let started: std::io::Result<std::process::ExitStatus> = started;
    match started {
        Ok(status) => exit(status.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("cannot start {}: {e}", program.display());
            exit(1);
        }
    }
}
