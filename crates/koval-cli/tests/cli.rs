#![forbid(unsafe_code)]

//! Exit codes and refusals of the `koval` binary itself, which is what CI and scripts rely on.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BASELINE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/kernels/rust_baseline/src/main.rs"
);

fn work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("koval_cli_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

fn koval(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_koval"))
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("run koval")
}

#[test]
fn evaluate_refuses_a_forbidden_candidate_before_compiling_anything() {
    let dir = work_dir("evaluate");
    std::fs::write(
        dir.join("cand.rs"),
        "use std as s;\nfn main() { let _ = s::fs::read(\"/etc/hostname\"); }\n",
    )
    .expect("write candidate");
    let out = koval(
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
fn a_wrong_answer_and_an_unwritable_report_exit_with_an_error() {
    let dir = work_dir("exit_codes");
    std::fs::write(dir.join("empty.rs"), "fn main() {}\n").expect("write candidate");
    let evaluate = ["evaluate", "--baseline", BASELINE, "--candidate"];
    let short = ["--workdir", "ws", "--bench-runs", "1"];
    let wrong = koval(&dir, &[&evaluate[..], &["empty.rs"], &short[..]].concat());
    assert!(!wrong.status.success());
    let err = String::from_utf8_lossy(&wrong.stderr);
    assert!(err.contains("failed verification"), "{err}");
    let arena = ["arena", "--target", BASELINE, "--entry", BASELINE];
    let report = ["--report-json", "missing/report.json"];
    let unwritten = koval(&dir, &[&arena[..], &report[..], &short[..]].concat());
    assert!(!unwritten.status.success());
    let err = String::from_utf8_lossy(&unwritten.stderr);
    assert!(err.contains("failed writing arena JSON"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_prints_a_summary_and_json_only_when_asked() {
    let dir = work_dir("summary");
    for i in 0..9 {
        std::fs::create_dir_all(dir.join("mine")).expect("examples");
        std::fs::write(dir.join(format!("mine/{i}")), format!("k{i}={i};\n")).expect("example");
    }
    let args = [
        "evaluate",
        "--baseline",
        BASELINE,
        "--candidate",
        BASELINE,
        "--corpus-dir",
        "mine",
        "--workdir",
        "ws",
        "--bench-runs",
        "1",
    ];
    let out = koval(&dir, &args);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(out.status.success(), "{stderr}");
    for line in [
        "Answers  identical",
        // The duel keeps two of the nine for itself.
        "(7 of yours)",
        "Time ",
        "Memory ",
        "Size ",
    ] {
        assert!(stdout.contains(line), "{line} is missing:\n{stdout}");
    }
    assert!(stderr.contains("[5/5]"), "{stderr}");
    assert_eq!(stderr.matches("of your examples").count(), 1, "{stderr}");

    // The old command keeps the output its scripts read.
    let old = Command::new(env!("CARGO_BIN_EXE_redforge"))
        .current_dir(&dir)
        .args(args)
        .output()
        .expect("run redforge");
    for out in [koval(&dir, &[&args[..], &["--json"]].concat()), old] {
        let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("only JSON");
        assert_eq!(json["report"]["gate1"]["passed"], true);
        let gnu_time = cfg!(target_os = "linux") && Path::new("/usr/bin/time").exists();
        if cfg!(windows) || gnu_time {
            let peak = &json["report"]["telemetry"]["hw"]["peak_rss_kb"];
            assert!(peak.as_u64() > Some(0), "{peak}");
            assert!(!json["duel_details"]["peak_memory_kb"].is_null());
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "ai")]
#[test]
fn reading_the_memory_creates_nothing() {
    let dir = work_dir("memory");
    let out = koval(&dir, &["memory"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Nothing learned yet"), "{stdout}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Reads its input, a file and an argument, writes a file and ends with a code of its own.
const PROGRAM: &str = r#"
use std::io::Read;
fn main() {
    if std::env::args().any(|a| a == "--version") {
        return println!("{}", if cfg!(after) { "2" } else { "1" });
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let file = std::fs::read_to_string("data/in.txt").unwrap();
    let arg = std::env::args().nth(1).unwrap();
    assert!(std::env::var_os("KOVAL_TEST_SECRET").is_none());
    let x = if cfg!(after) { 1.0005 } else { 1.0 };
    std::fs::write("out.txt", format!("x={x}\n")).unwrap();
    let level = if cfg!(after) { b"\x0b" } else { b"\x0a" };
    std::fs::write("out.pgm", [b"P5 1 1 255\n", &level[..]].concat()).unwrap();
    println!("{input}{file}{arg}");
    std::process::exit(3);
}
"#;

#[test]
fn two_builds_of_a_program_are_compared_with_their_own_files() {
    let dir = work_dir("program");
    std::fs::create_dir_all(dir.join("files/data")).expect("files");
    std::fs::write(dir.join("files/data/in.txt"), "file\n").expect("file");
    std::fs::write(dir.join("input"), "input\n").expect("input");
    std::fs::write(dir.join("main.rs"), PROGRAM).expect("source");
    let exe = |name: &str| format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let (before, after) = (exe("before"), exe("after"));
    for (out, cfg) in [(&before, "original"), (&after, "after")] {
        let built = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .current_dir(&dir)
            .args(["main.rs", "-A", "warnings", "--cfg", cfg, "-o", out])
            .status()
            .expect("run rustc");
        assert!(built.success());
    }
    let run = |options: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_koval"))
            .current_dir(&dir)
            .env("KOVAL_TEST_SECRET", "secret")
            .args(["program", "--before", &before, "--after", &after])
            .args(["--stdin", "input", "--files", "files", "--rounds", "6"])
            .args(options)
            .args(["--", "two words"])
            .output()
            .expect("run koval");
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (out.status.success(), text(&out.stdout), text(&out.stderr))
    };

    // One time in twenty the noise of so short a program looks like a difference.
    let fine = |ok: bool, stderr: &str| ok || stderr.contains("worse for this goal");

    let (ok, stdout, stderr) = run(&["--startup-arg=--version"]);
    assert!(fine(ok, &stderr), "{stdout}{stderr}");
    for line in [
        "identical on every run",
        "Time ",
        "Startup ",
        "Memory ",
        "Size ",
    ] {
        assert!(stdout.contains(line), "{line} is missing:\n{stdout}");
    }

    assert!(stdout.contains("both ended with code 3"), "{stdout}");

    let (ok, stdout, stderr) = run(&["--output", "out.txt"]);
    assert!(
        !ok && stdout.contains("out.txt differs"),
        "{stdout}{stderr}"
    );

    let (ok, stdout, stderr) = run(&["--output", "out.txt", "--tolerance", "0.001", "--json"]);
    assert!(fine(ok, &stderr), "{stdout}{stderr}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("only JSON");
    assert_eq!(json["exit_code"], 3);
    assert_eq!(json["same_answers"], true);
    assert_eq!(json["identical"], false);
    if cfg!(windows) || Path::new("/usr/bin/time").exists() {
        assert!(json["peak_memory_kb"]["candidate"]["median"].as_u64() > Some(0));
    }

    let (ok, stdout, _) = run(&["--output", "out.pgm", "--picture-max", "0.5"]);
    assert!(!ok && stdout.contains("1.00 levels away"), "{stdout}");
    let limits = ["--picture-max", "1", "--picture-average", "1"];
    let (ok, stdout, stderr) = run(&[&["--output", "out.pgm"], &limits[..]].concat());
    assert!(
        fine(ok, &stderr) && stdout.contains("up to 1.00 of 255"),
        "{stdout}{stderr}"
    );
    let (ok, _, stderr) = run(&["--picture-average", "1"]);
    assert!(!ok && stderr.contains("--picture-max"), "{stderr}");

    // Nothing that small makes a program half its size. A busy machine must not give another reason.
    let half = ["--goal", "size", "--min-gain", "50", "--max-slower", "1000"];
    let (ok, stdout, stderr) = run(&half);
    assert!(!ok && stdout.contains("not enough"), "{stdout}{stderr}");

    let budget = |program: &str, options: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_koval"))
            .current_dir(&dir)
            .args(["budget", "--program", program, "--rounds", "6"])
            .args(["--stdin", "input", "--files", "files"])
            .args(options)
            .args(["--", "two words"])
            .output()
            .expect("run koval");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.success(), stderr)
    };
    let (ok, stderr) = budget(&before, &[]);
    assert!(!ok && stderr.contains("reading the mark"), "{stderr}");
    let (ok, stderr) = budget(&before, &["--save"]);
    assert!(ok && dir.join("koval-mark.json").exists(), "{stderr}");
    let (ok, stderr) = budget(&before, &[]);
    assert!(ok, "{stderr}");
    // Bytes after the end of a program do not change what it does.
    let mut larger = std::fs::read(dir.join(&before)).expect("program");
    larger.resize(larger.len() * 2, 0);
    std::fs::write(dir.join(&after), larger).expect("larger program");
    let (ok, stderr) = budget(&after, &[]);
    assert!(!ok && stderr.contains("over the budget: size"), "{stderr}");
    let (ok, stderr) = budget(&after, &["--max-larger", "150"]);
    assert!(ok, "{stderr}");

    let (ok, _, stderr) = run(&["--output", "missing.txt"]);
    assert!(
        !ok && stderr.contains("the original: it did not write"),
        "{stderr}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs Valgrind and nm: run it with `-- --ignored`"]
fn hotspots_name_the_function_that_does_the_work() {
    let dir = work_dir("hotspots");
    std::fs::write(
        dir.join("main.rs"),
        r#"
#[inline(never)]
fn heavy_work(n: u64) -> u64 {
    (0..n).fold(7, |x, i| std::hint::black_box(x ^ i).wrapping_mul(31))
}
#[inline(never)]
fn keeps_memory() -> Vec<u8> {
    vec![1; 3_000_000]
}
fn main() {
    println!("{} {}", heavy_work(3_000_000), keeps_memory().len());
}
"#,
    )
    .expect("source");
    let program = format!("app{}", std::env::consts::EXE_SUFFIX);
    let built = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .current_dir(&dir)
        .args(["main.rs", "-O", "-o", &program])
        .status()
        .expect("run rustc");
    assert!(built.success());
    let out = koval(&dir, &["hotspots", "--program", &program, "--json"]);
    assert!(out.status.success());
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("only JSON");
    let first = |what: &str| {
        json[what]["spots"][0]["name"]
            .as_str()
            .unwrap_or("")
            .to_string()
    };
    assert!(first("instructions").contains("heavy_work"), "{json}");
    assert!(first("heap_at_peak").contains("keeps_memory"), "{json}");
    assert!(json["file_bytes"]["total"].as_u64() > Some(0), "{json}");
    assert_eq!(json["missing"].as_array().map(Vec::len), Some(0), "{json}");
    let stripped = Command::new("strip").arg(dir.join(&program)).status();
    assert!(stripped.expect("run strip").success());
    let out = koval(&dir, &["hotspots", "--program", &program]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("without `strip`"), "{text}");
    assert!(!text.contains("???"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs Valgrind, nm and cc: run it with `-- --ignored`"]
fn hotspots_follow_other_processes_and_keep_equal_names_apart() {
    let dir = work_dir("hotspots_c");
    let work = |rounds: u32| {
        format!(
            "static __attribute__((noinline)) unsigned work(unsigned x) {{\n\
             for (unsigned i = 0; i < {rounds}u; i++) x = (x ^ i) * 31u;\nreturn x; }}\n"
        )
    };
    let main = "#include <stdlib.h>\nunsigned other(unsigned);\nint main(int n, char **v) {\n\
        if (n > 1) return system(\"exec \\\"$KOVAL_APP\\\"\") != 0;\n\
        volatile unsigned x = work(n) + other(n); (void)x; return 0; }\n";
    std::fs::write(dir.join("a.c"), work(200_000) + main).expect("source");
    let other = "unsigned other(unsigned x) { return work(x); }\n";
    std::fs::write(dir.join("b.c"), work(100_000) + other).expect("source");
    let built = Command::new("cc")
        .current_dir(&dir)
        .args(["-O1", "-g", "a.c", "b.c", "-o", "app"])
        .status()
        .expect("run cc");
    assert!(built.success());
    let app = dir.join("app");
    let measure = |args: &[&str]| -> serde_json::Value {
        let out = Command::new(env!("CARGO_BIN_EXE_koval"))
            .current_dir(&dir)
            .env("KOVAL_APP", &app)
            .args(["hotspots", "--program", "app", "--json"])
            .args(["--pass-env", "KOVAL_APP"])
            .args(args)
            .output()
            .expect("run koval");
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice(&out.stdout).expect("only JSON")
    };
    let name = |json: &serde_json::Value, what: &str, i: usize| {
        let name = json[what]["spots"][i]["name"].as_str();
        name.unwrap_or("").to_string()
    };
    let alone = measure(&[]);
    let (first, second) = (
        name(&alone, "instructions", 0),
        name(&alone, "instructions", 1),
    );
    assert!(
        first.starts_with("work (") && first.ends_with("a.c)"),
        "{alone}"
    );
    assert!(
        second.starts_with("work (") && second.ends_with("b.c)"),
        "{alone}"
    );
    // Here the work is in a process that the program starts.
    let launcher = measure(&["--", "launch"]);
    assert!(
        name(&launcher, "instructions", 0).starts_with("work ("),
        "{launcher}"
    );
    assert!(
        launcher["missing"].to_string().contains("more processes"),
        "{launcher}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_misspelled_option_is_refused_with_the_valid_values() {
    let dir = work_dir("typos");
    for (option, value, valid) in [
        ("--security-profile", "strickt", "relaxed"),
        ("--corpus-profile", "stres", "standard"),
        ("--langs", "rust,zigg", "zig"),
        ("--entry", "rust:llmv:a.rs", "llvm"),
    ] {
        let out = koval(&dir, &["arena", "--target", "absent.rs", option, value]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains(valid),
            "{option}: {err}"
        );
    }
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
    let lenient = koval(&dir, &args);
    assert_eq!(lenient.status.code(), Some(0));

    args.push("--require-all");
    let strict = koval(&dir, &args);
    assert_eq!(strict.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(stderr.contains("1 not verified"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strict_batch_requires_opt_in_before_compiling() {
    let dir = work_dir("batch_policy");
    // A non-executable wrapper also models an installed but unusable sandbox.
    std::fs::write(dir.join("bwrap"), b"unavailable").unwrap();
    let mut args = vec![
        "arena",
        "--target",
        "absent.rs",
        "--candidates-file",
        "batch.json",
        "--workdir",
        "ws",
    ];
    let denied = koval_on_an_empty_machine(&dir, &args);
    assert!(!denied.status.success());
    let err = String::from_utf8_lossy(&denied.stderr);
    assert!(
        err.contains("--allow-unsandboxed") && err.contains("bubblewrap"),
        "{err}"
    );
    assert!(!dir.join("ws").exists());
    args.push("--dry-run");
    let dry = koval_on_an_empty_machine(&dir, &args);
    assert!(String::from_utf8_lossy(&dry.stderr).contains("failed reading baseline"));
    args.pop();
    args.push("--allow-unsandboxed");
    let allowed = koval_on_an_empty_machine(&dir, &args);
    let err = String::from_utf8_lossy(&allowed.stderr);
    assert!(err.contains("failed reading baseline"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Runs `koval` where no compiler can be found and nobody can answer a question.
fn koval_on_an_empty_machine(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_koval"))
        .current_dir(home)
        .env("PATH", home)
        .env("HOME", home)
        .args(args)
        .output()
        .expect("run koval")
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn setup_shows_the_plan_and_downloads_nothing_without_a_yes() {
    let home = work_dir("setup");
    let out = koval_on_an_empty_machine(&home, &["setup", "zig"]);
    assert_eq!(out.status.code(), Some(1));
    let plan = String::from_utf8_lossy(&out.stdout);
    assert!(plan.contains("https://ziglang.org/"), "{plan}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("nothing was downloaded"), "{stderr}");
    assert_eq!(std::fs::read_dir(&home).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn setup_refuses_a_language_it_does_not_know() {
    let home = work_dir("setup_unknown");
    let out = koval_on_an_empty_machine(&home, &["setup", "cobble", "--yes"]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown language `cobble`"), "{stderr}");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn modules_lists_what_is_missing_and_how_to_get_it() {
    let home = work_dir("modules");
    let out = koval_on_an_empty_machine(&home, &["modules"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    for id in [
        "rust", "forge", "blood", "zig", "c", "rattle", "go", "ai", "js",
    ] {
        let line = stdout.lines().find(|l| l.split(' ').next() == Some(id));
        assert!(line.is_some(), "{id} is not listed:\n{stdout}");
    }
    assert!(!stdout.contains("installed:"), "{stdout}");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn the_old_command_runs_the_new_one_and_keeps_its_exit_code() {
    let dir = work_dir("old_name");
    let old = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_redforge"))
            .current_dir(&dir)
            .args(args)
            .output()
            .expect("run redforge")
    };
    let version = old(&["--version"]);
    assert!(version.status.success());
    assert_eq!(version.stdout, koval(&dir, &["--version"]).stdout);
    let refused = ["arena", "--target", "absent.rs"];
    let expected = koval(&dir, &refused).status.code();
    assert_ne!(expected, Some(0));
    assert_eq!(old(&refused).status.code(), expected);
    let _ = std::fs::remove_dir_all(&dir);
}
