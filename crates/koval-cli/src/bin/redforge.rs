//! The old name of the command: runs the `koval` installed next to it with the same arguments.
#![forbid(unsafe_code)]

use std::process::{Command, exit};

fn main() {
    let name = format!("koval{}", std::env::consts::EXE_SUFFIX);
    let program = match std::env::current_exe() {
        Ok(path) => path.with_file_name(&name),
        Err(_) => name.into(),
    };
    eprintln!("note: `redforge` is now `koval`; this name keeps working");
    match Command::new(&program)
        .args(std::env::args_os().skip(1))
        .status()
    {
        Ok(status) => exit(status.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("cannot start {}: {e}", program.display());
            exit(1);
        }
    }
}
