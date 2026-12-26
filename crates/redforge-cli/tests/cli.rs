#![forbid(unsafe_code)]

//! Exit codes and refusals of the `redforge` binary itself, which is what CI and scripts rely on.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BASELINE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/kernels/rust_baseline/src/main.rs"
);

fn work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("redforge_cli_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

fn redforge(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_redforge"))
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("run redforge")
}

#[test]
fn evaluate_refuses_a_forbidden_candidate_before_compiling_anything() {
    let dir = work_dir("evaluate");
    std::fs::write(
        dir.join("cand.rs"),
        "use std as s;\nfn main() { let _ = s::fs::read(\"/etc/hostname\"); }\n",
    )
    .expect("write candidate");
    let out = redforge(
        &dir,
        &[
            "evaluate",
            "--baseline",
            BASELINE,
            "--candidate",
            "cand.rs",
            "--workdir",
            "ws",
        ],
    );
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("rejected before compiling"), "{stderr}");
    assert!(!dir.join("ws").exists(), "nothing may be compiled");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arena_only_fails_on_an_unverified_entry_when_asked_to() {
    let dir = work_dir("require_all");
    std::fs::write(
        dir.join("broken.rs"),
        "fn main() { let x: u8 = \"text\"; }\n",
    )
    .expect("write entry");
    let mut args = vec![
        "arena",
        "--target",
        BASELINE,
        "--entry",
        "rust:llvm:broken.rs",
        "--bench-runs",
        "1",
        "--dry-run",
        "--workdir",
        "ws",
    ];
    let lenient = redforge(&dir, &args);
    assert_eq!(lenient.status.code(), Some(0));

    args.push("--require-all");
    let strict = redforge(&dir, &args);
    assert_eq!(strict.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(stderr.contains("1 not verified"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}
