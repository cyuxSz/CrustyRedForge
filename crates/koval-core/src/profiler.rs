#![forbid(unsafe_code)]

use crate::contract::Language;
use crate::program::Invocation;
use crate::sandbox::{
    PrivateDir, RunPolicy, SandboxedRun, canonical, random_tag, resolve_exe_path,
};
use crate::supervisor::{Captured, Limits, MAX_STDERR_BYTES, StdinSource, run_supervised};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub peak_rss_kb: u64,
    pub minor_page_faults: Option<u64>,
    pub major_page_faults: Option<u64>,
    pub instructions: Option<u64>,
    pub cycles: Option<u64>,
    pub cache_misses: Option<u64>,
    pub branch_misses: Option<u64>,
    pub gpu_ms: Option<f64>,
    pub vram_kb: Option<u64>,
    pub blood_profile_summary: Option<String>,
    pub blood_budget_warnings: Vec<String>,
}

impl HardwareProfile {
    pub fn ipc(&self) -> Option<f64> {
        match (self.instructions, self.cycles) {
            (Some(i), Some(c)) if c > 0 => Some((i as f64) / (c as f64)),
            _ => None,
        }
    }

    pub fn format_digest(&self) -> String {
        self.digest(true)
    }

    /// Free-form profile lines share a pipe with the candidate.
    pub fn model_digest(&self) -> String {
        self.digest(false)
    }

    fn digest(&self, local: bool) -> String {
        let mut parts = vec![if self.peak_rss_kb == 0 {
            "peak_rss=unavailable".into()
        } else {
            format!("peak_rss={}KB", self.peak_rss_kb)
        }];
        if let Some(mf) = self.minor_page_faults {
            parts.push(format!("minor_faults={mf}"));
        }
        if let Some(inst) = self.instructions {
            parts.push(format!("instructions={inst}"));
        }
        if let Some(ipc) = self.ipc() {
            parts.push(format!("IPC={ipc:.2}"));
        }
        if let Some(cm) = self.cache_misses {
            parts.push(format!("cache_misses={cm}"));
        }
        if let Some(bm) = self.branch_misses {
            parts.push(format!("branch_misses={bm}"));
        }
        if let Some(gms) = self.gpu_ms {
            parts.push(format!("gpu_ms={gms:.3}"));
        }
        if let Some(vram) = self.vram_kb {
            parts.push(format!("vram={}KB", vram));
        }
        if local && let Some(bp) = &self.blood_profile_summary {
            parts.push(format!("blood_profile=[{bp}]"));
        }
        if local && !self.blood_budget_warnings.is_empty() {
            parts.push(format!(
                "budget_warnings=[{}]",
                self.blood_budget_warnings.join(" ; ")
            ));
        }
        parts.join(", ")
    }
}

/// Parses optional `KOVAL_METRIC:key=val` markers emitted on stderr by GPU/instrumented kernels.
pub fn parse_stderr_gpu_markers(stderr: &str) -> (Option<f64>, Option<u64>) {
    let mut gpu_ms = None;
    let mut vram_kb = None;
    for line in stderr.lines() {
        let line = line.trim();
        if let Some(rest) = line
            .strip_prefix("KOVAL_METRIC:")
            .or_else(|| line.strip_prefix("REDFORGE_METRIC:"))
        {
            if let Some(v) = rest.strip_prefix("gpu_ms=") {
                gpu_ms = v.trim().parse::<f64>().ok();
            } else if let Some(v) = rest.strip_prefix("vram_kb=") {
                vram_kb = v.trim().parse::<u64>().ok();
            }
        }
    }
    (gpu_ms, vram_kb)
}

pub(crate) struct TempInputFile {
    path: PathBuf,
}

impl TempInputFile {
    pub(crate) fn create(data: &[u8]) -> Option<Self> {
        let path = std::env::temp_dir().join(format!("koval_prof_in_{}.bin", random_tag()));
        // Fails on a file or a link that is already there instead of writing through it.
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .open(&path)
            .ok()?;
        let input = Self { path };
        file.write_all(data).ok()?;
        Some(input)
    }

    pub(crate) fn open_stdio(&self) -> Option<Stdio> {
        File::open(&self.path).ok().map(Stdio::from)
    }
}

impl Drop for TempInputFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Runs a profiler subprocess with redirected file stdin (no stdin/stdout pipe deadlocks even for
/// payloads over 1 MB) under the shared watchdog and output caps.
fn run_with_timeout(
    cmd: Command,
    stdin_file: Option<&TempInputFile>,
    capture_stdout: bool,
    timeout_ms: u64,
) -> Result<Captured, String> {
    let stdin = match stdin_file {
        Some(tf) => StdinSource::Handle(
            tf.open_stdio()
                .ok_or_else(|| "cannot reopen the input file".to_string())?,
        ),
        None => StdinSource::Null,
    };
    let limits = Limits {
        // Profiler reports are short; the candidate's own stdout is never captured here.
        max_stdout_bytes: MAX_STDERR_BYTES,
        ..Limits::with_timeout(timeout_ms)
    };
    run_supervised(cmd, stdin, capture_stdout, &limits)
}

/// Collects Peak RSS + page faults (GNU `/usr/bin/time -v` on Linux, the peak working set on Windows),
/// Linux `perf stat` PMU counters, and `blood profile` summary for Blood candidates.
#[allow(clippy::too_many_arguments)]
pub fn collect_hardware_profile(
    binary: &Path,
    work_dir: Option<&Path>,
    language: Language,
    wire_input: &[u8],
    stderr_sample: &str,
    budget_warnings: Vec<String>,
    timeout_ms: u64,
) -> HardwareProfile {
    let Some(tmp_in) = TempInputFile::create(wire_input) else {
        let mut prof = HardwareProfile::default();
        let (gpu_ms, vram_kb) = parse_stderr_gpu_markers(stderr_sample);
        prof.gpu_ms = gpu_ms;
        prof.vram_kb = vram_kb;
        prof.blood_budget_warnings = budget_warnings;
        return prof;
    };
    collect_hardware_profile_with_file(
        binary,
        work_dir,
        language,
        &tmp_in,
        stderr_sample,
        budget_warnings,
        timeout_ms,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_hardware_profile_with_file(
    binary: &Path,
    work_dir: Option<&Path>,
    language: Language,
    tmp_in: &TempInputFile,
    stderr_sample: &str,
    budget_warnings: Vec<String>,
    timeout_ms: u64,
) -> HardwareProfile {
    let mut prof = HardwareProfile::default();
    let (gpu_ms, vram_kb) = parse_stderr_gpu_markers(stderr_sample);
    prof.gpu_ms = gpu_ms;
    prof.vram_kb = vram_kb;
    prof.blood_budget_warnings = budget_warnings;
    let policy = RunPolicy::for_gate2(language);

    if Path::new("/usr/bin/time").exists() {
        collect_linux_gnu_time(&mut prof, binary, tmp_in, timeout_ms, policy);
    } else if windows_peak_works()
        && let Some(rss_kb) = measure_windows_peak_rss_kb(binary, tmp_in, timeout_ms)
    {
        prof.peak_rss_kb = rss_kb;
    }

    collect_linux_perf(&mut prof, binary, tmp_in, timeout_ms, policy);

    if language == Language::Blood
        && let Some(wd) = work_dir
    {
        prof.blood_profile_summary = collect_blood_profile_summary(wd, binary, tmp_in, timeout_ms)
            .map(|s| crate::sandbox::untrusted_output(&s));
    }

    prof
}

fn collect_linux_gnu_time(
    prof: &mut HardwareProfile,
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
    policy: RunPolicy,
) {
    let tag = random_tag();
    // Starts on a new line because the candidate may leave its last one open.
    let cmd = SandboxedRun::new(Path::new("/usr/bin/time"), timeout_ms, policy)
        .arg("-f")
        .arg(format!("\n{tag} %M %R %F"))
        .file_arg(binary)
        .into_command();
    if let Ok(out) = run_with_timeout(cmd, Some(tmp_in), false, timeout_ms)
        && out.status.success()
        && let Some([rss, minor, major]) = parse_time_report(&out.stderr, &tag)
    {
        prof.peak_rss_kb = rss;
        prof.minor_page_faults = Some(minor);
        prof.major_page_faults = Some(major);
    }
}

/// The candidate writes to the same pipe. Measuring from outside the sandbox would count the
/// sandbox too, so the report carries a random tag and a second line with it voids the figures.
fn parse_time_report(stderr: &str, tag: &str) -> Option<[u64; 3]> {
    let mut tagged = stderr.lines().filter(|line| line.contains(tag));
    let line = tagged.next()?;
    if tagged.next().is_some() {
        return None;
    }
    let mut fields = line.strip_prefix(tag)?.split_ascii_whitespace();
    let mut next = || fields.next()?.parse::<u64>().ok();
    Some([next()?, next()?, next()?])
}

/// Peak memory of one run in KB, when this system can measure it.
pub(crate) fn measure_peak_rss_kb(
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
    policy: RunPolicy,
) -> Option<u64> {
    if cfg!(windows) {
        // Where it cannot work, every run would wait for the whole limit.
        return windows_peak_works()
            .then(|| measure_windows_peak_rss_kb(binary, tmp_in, timeout_ms))
            .flatten();
    }
    let mut prof = HardwareProfile::default();
    if Path::new("/usr/bin/time").exists() {
        collect_linux_gnu_time(&mut prof, binary, tmp_in, timeout_ms, policy);
    }
    Some(prof.peak_rss_kb).filter(|&rss| rss > 0)
}

/// Memory requests of one run according to `valgrind`, if it is installed. Only for languages
/// that allocate through `malloc`: for the others it would report zero, which is not true.
pub(crate) fn count_heap_requests(
    binary: &Path,
    language: Language,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) -> Option<u64> {
    if !cfg!(target_os = "linux")
        || !matches!(language, Language::Rust | Language::C | Language::Cpp)
    {
        return None;
    }
    let valgrind = resolve_exe_path("valgrind")?;
    let policy = RunPolicy {
        disable_as_limit: true,
        ..RunPolicy::for_gate2(language)
    };
    // Valgrind runs programs tens of times slower.
    let timeout_ms = timeout_ms.max(HEAP_COUNT_MIN_MS);
    let cmd = SandboxedRun::new(&valgrind, timeout_ms, policy)
        .arg("--leak-check=no")
        .arg("--undef-value-errors=no")
        .file_arg(binary)
        .into_command();
    let out = run_with_timeout(cmd, Some(tmp_in), false, timeout_ms).ok()?;
    out.status
        .success()
        .then(|| parse_heap_requests(&out.stderr))?
}

const HEAP_COUNT_MIN_MS: u64 = 30_000;

fn parse_heap_requests(stderr: &str) -> Option<u64> {
    let mut totals = stderr
        .lines()
        .filter_map(|line| line.split_once("total heap usage: "));
    let (_, total) = totals.next()?;
    if totals.next().is_some() {
        return None;
    }
    total.split_once(" allocs")?.0.replace(',', "").parse().ok()
}

fn collect_linux_perf(
    prof: &mut HardwareProfile,
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
    policy: RunPolicy,
) {
    let Some(perf_bin) = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join("perf"))
            .find(|p| p.is_file())
    }) else {
        return;
    };
    let separator = format!("|{}|", random_tag());
    let cmd = SandboxedRun::new(&perf_bin, timeout_ms, policy)
        .readable(Path::new("/sys"))
        .arg("stat")
        .arg(format!("-x{separator}"))
        .arg("-e")
        .arg("instructions,cycles,cache-misses,branch-misses")
        .arg("--")
        .file_arg(binary)
        .into_command();

    if let Ok(out) = run_with_timeout(cmd, Some(tmp_in), false, timeout_ms)
        && out.status.success()
    {
        let count = |event| sum_perf_counters(&out.stderr, &separator, event);
        prof.instructions = count("instructions");
        prof.cycles = count("cycles");
        prof.cache_misses = count("cache-misses");
        prof.branch_misses = count("branch-misses");
    }
}

/// Processors with two kinds of cores report one line for each, and a kind the program never ran
/// on says `<not counted>`. The same line twice means the candidate wrote one of them.
fn sum_perf_counters(stderr: &str, separator: &str, event: &str) -> Option<u64> {
    let mut seen = Vec::new();
    let mut total = None;
    for line in stderr.lines() {
        let cols: Vec<&str> = line.split(separator).collect();
        let Some(name) = cols.get(2).copied().filter(|name| name.contains(event)) else {
            continue;
        };
        if seen.contains(&name) {
            return None;
        }
        seen.push(name);
        if let Ok(value) = cols[0].trim().parse::<u64>() {
            total = Some(value.saturating_add(total.unwrap_or(0)));
        }
    }
    total
}

/// `blood profile` compiles an instrumented build before it runs anything, so the time allowed
/// for one run of the candidate is not enough on a busy machine.
const BLOOD_PROFILE_MIN_MS: u64 = 60_000;

fn read_blood_package_entry(work_dir: &Path) -> Option<String> {
    let manifest = fs::read_to_string(work_dir.join("package.blood")).ok()?;
    for line in manifest.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("entry:") {
            let val = rest.trim().trim_matches('"').trim_end_matches(',').trim();
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

/// Copy of a package for `blood profile`, with its own compiler cache. The profiler builds and runs
/// the candidate, so neither the verified package nor the shared cache can be within its reach.
fn copy_blood_package(work_dir: &Path) -> std::io::Result<PrivateDir> {
    let copy = PrivateDir::new("koval_blood_profile")?;
    for dir in ["package/src", "cache", "tmp"] {
        fs::create_dir_all(copy.path().join(dir))?;
    }
    for file in ["package.blood", "src/main.blood"] {
        let from = work_dir.join(file);
        if from.is_file() {
            fs::copy(from, copy.path().join("package").join(file))?;
        }
    }
    Ok(copy)
}

/// Runs `blood profile <ENTRY>` on a copy of the candidate package (falling back to `--bin`) under
/// the same isolation as every other run, extracting static traps, runtime allocs, and live heap
/// stats. Surfaces explicit diagnostics on error instead of silently hiding failures.
fn collect_blood_profile_summary(
    work_dir: &Path,
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) -> Option<String> {
    let blood = resolve_exe_path(if cfg!(windows) { "blood.exe" } else { "blood" })?;
    // `~/.blood/bin/blood` is a link: the compiler needs the directory it points into.
    let toolchain = canonical(&blood).unwrap_or(blood);
    let copy = match copy_blood_package(work_dir) {
        Ok(copy) => copy,
        Err(e) => return Some(format!("blood profile error: copying the package: {e}")),
    };
    let (package, cache, tmp) = (
        copy.path().join("package"),
        copy.path().join("cache"),
        copy.path().join("tmp"),
    );
    let timeout_ms = timeout_ms.max(BLOOD_PROFILE_MIN_MS);
    let policy = RunPolicy {
        disable_as_limit: true,
        ..RunPolicy::default()
    };
    // The compiler works on several threads, so its processor time can exceed the clock.
    let mut run = SandboxedRun::new(&toolchain, timeout_ms.saturating_mul(4), policy)
        .readable(toolchain.parent().unwrap_or(&toolchain))
        .writable_dir(copy.path())
        .current_dir(&package)
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("HOME", copy.path())
        .env("TMPDIR", &tmp)
        .env("NO_COLOR", "1")
        .env("BLOOD_CACHE_DIR", &cache)
        .env("BLOOD_CACHE_MAX_GB", "2")
        .arg("--no-color")
        .arg("profile");
    run = match read_blood_package_entry(work_dir) {
        Some(entry) => run.arg(entry).arg("--release"),
        None => run.arg("--bin").file_arg(binary),
    };
    for arg in [
        "--alloc",
        "--heap-live",
        "--no-checksum",
        "--runs",
        "1",
        "--warmup",
        "0",
    ] {
        run = run.arg(arg);
    }
    let mut cmd = run.into_command();
    if cfg!(windows) {
        // Nothing isolates a run there, and the linker is found through the environment.
        cmd.envs(std::env::vars_os().filter(|(key, _)| {
            !["HOME", "TMPDIR", "NO_COLOR", "BLOOD_CACHE_DIR"]
                .iter()
                .any(|own| key.eq_ignore_ascii_case(own))
        }));
        crate::compiler::strip_secret_env_vars(&mut cmd);
    }

    let out = match run_with_timeout(cmd, Some(tmp_in), true, timeout_ms) {
        Ok(o) => o,
        Err(e) => return Some(format!("blood profile error: {e}")),
    };

    let combined = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), out.stderr);
    if !out.status.success() {
        let first_err = combined
            .lines()
            .map(str::trim)
            .find(|l| {
                !l.is_empty()
                    && !l.contains("for the workspace store; default stores live in the user cache")
            })
            .unwrap_or("non-zero exit status");
        return Some(format!("blood profile error: {first_err}"));
    }

    let summary_lines: Vec<String> = combined
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty()
                && !l.contains("for the workspace store; default stores live in the user cache")
                && (l.starts_with("run (med")
                    || l.starts_with("ALLOC:")
                    || l.starts_with("HEAP LIVE")
                    || l.contains("LoopTrap")
                    || l.contains("traps=")
                    || l.contains("spills=")
                    || l.contains("buf-copies")
                    || l.contains('%'))
        })
        .take(6)
        .map(|s| s.to_string())
        .collect();

    if summary_lines.is_empty() {
        Some("blood profile completed (no summary counters reported)".into())
    } else {
        Some(summary_lines.join(" | "))
    }
}

/// Everything this script starts sees a clean environment. Its own holds only what it needs to
/// compile the call that reads the peak of a process that has already ended.
fn rss_command(binary: &Path, input: &Path, timeout_ms: u64) -> Command {
    let mut cmd = Command::new("powershell");
    cmd.env_clear()
        .env("KOVAL_PEAK_PROGRAM", binary)
        .env("KOVAL_PEAK_INPUT", input)
        .env("KOVAL_PEAK_MS", timeout_ms.to_string())
        .env("TEMP", std::env::temp_dir())
        .env("TMP", std::env::temp_dir());
    if let Some(root) = std::env::var_os("SYSTEMROOT") {
        cmd.env("SYSTEMROOT", root);
    }
    let script = include_str!("windows_peak.ps1");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", script]);
    #[cfg(windows)]
    {
        // A console of its own, so its encoding can change without touching the one of the user.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, CREATE_NO_WINDOW);
    }
    cmd
}

fn measure_windows_peak_rss_kb(
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) -> Option<u64> {
    let timeout_ms = timeout_ms.max(250);
    // `CreateProcess` looks for a relative program in other folders first.
    let binary = std::path::absolute(binary).ok()?;
    peak_from_script(rss_command(&binary, &tmp_in.path, timeout_ms), timeout_ms)
}

fn peak_from_script(cmd: Command, timeout_ms: u64) -> Option<u64> {
    // The script keeps the limit of the program; the rest is for PowerShell to start.
    let out = run_with_timeout(cmd, None, true, timeout_ms.saturating_add(45_000)).ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .find_map(|l| l.trim().parse::<u64>().ok())
        .filter(|&kb| kb > 0)
}

/// One argument the way Windows programs split their command line.
fn quote_argument(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '\n', '\u{b}', '"']) {
        return arg.into();
    }
    let mut quoted = String::from('"');
    let mut backslashes = 0;
    for c in arg.chars() {
        // Backslashes only count as an escape in front of a quote.
        if c == '"' {
            quoted.push_str(&"\\".repeat(backslashes + 1));
        }
        backslashes = if c == '\\' { backslashes + 1 } else { 0 };
        quoted.push(c);
    }
    quoted.push_str(&"\\".repeat(backslashes));
    quoted.push('"');
    quoted
}

/// Peak memory in KB of one run of a program of the user, if it ends with `exit_code`, and what it
/// printed.
pub(crate) fn measure_program_peak_kb(
    program: &Invocation,
    dir: &Path,
    exit_code: i32,
) -> Option<(u64, Vec<u8>)> {
    let timeout_ms = program.timeout_ms.max(250);
    if cfg!(windows) {
        let empty = TempInputFile::create(b"")?;
        let kept = crate::sandbox::PrivateDir::new("koval_peak").ok()?;
        let printed = kept.path().join("stdout");
        let input = program.stdin.unwrap_or(&empty.path);
        let line: Vec<String> = program.args.iter().map(|a| quote_argument(a)).collect();
        let names: Vec<&str> = program.env.iter().map(|(key, _)| key.as_str()).collect();
        let mut cmd = rss_command(program.program, input, timeout_ms);
        cmd.envs(program.env.iter().map(|(key, value)| (key, value)))
            .env("KOVAL_PEAK_ARGS", line.join(" "))
            .env("KOVAL_PEAK_DIR", dir)
            .env("KOVAL_PEAK_STDOUT", &printed)
            .env("KOVAL_PEAK_EXIT", exit_code.to_string())
            .env("KOVAL_PEAK_KEEP", names.join(";"));
        let kb = peak_from_script(cmd, timeout_ms)?;
        return fs::read(&printed).ok().map(|stdout| (kb, stdout));
    }
    let time = Path::new("/usr/bin/time");
    if !time.exists() {
        return None;
    }
    let tag = random_tag();
    let mut cmd = Command::new(time);
    cmd.arg("-f")
        .arg(format!("\n{tag} %M %R %F"))
        .arg(program.program)
        .args(program.args);
    program.prepare(&mut cmd, dir);
    let limits = Limits {
        end_leftovers: true,
        ..Limits::with_timeout(timeout_ms)
    };
    let out = run_supervised(cmd, program.input().ok()?, true, &limits).ok()?;
    let [rss, ..] = parse_time_report(&out.stderr, &tag)?;
    (rss > 0 && out.status.code() == Some(exit_code)).then_some((rss, out.stdout))
}

/// Whether the peak memory of a short program can really be measured here. Tried once.
pub fn windows_peak_works() -> bool {
    static WORKS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WORKS.get_or_init(|| {
        cfg!(windows)
            && std::env::var_os("SYSTEMROOT").is_some_and(|root| {
                let sort = Path::new(&root).join("System32").join("sort.exe");
                TempInputFile::create(b"b\r\na\r\n").is_some_and(|input| {
                    measure_windows_peak_rss_kb(&sort, &input, 5_000).is_some()
                })
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_reach_a_windows_program_as_they_are() {
        for (arg, quoted) in [
            ("plain", "plain"),
            ("", "\"\""),
            ("two words", "\"two words\""),
            (r"C:\dir\", r"C:\dir\"),
            (r"C:\my dir\", r#""C:\my dir\\""#),
            (r#"say "hi""#, r#""say \"hi\"""#),
            (r#"a\"b"#, r#""a\\\"b""#),
        ] {
            assert_eq!(quote_argument(arg), quoted);
        }
    }

    #[test]
    fn windows_rss_clears_both_environments() {
        let cmd = rss_command(Path::new("file.exe"), Path::new("input"), 250);
        assert!(cmd.get_args().any(|arg| {
            arg.to_string_lossy()
                .contains("$info.EnvironmentVariables.Clear()")
        }));
        assert!(cmd.get_envs().all(|(key, _)| {
            let key = key.to_string_lossy().to_ascii_uppercase();
            key.starts_with("KOVAL_PEAK_") || ["SYSTEMROOT", "TEMP", "TMP"].contains(&key.as_str())
        }));
    }

    #[cfg(windows)]
    #[test]
    fn windows_measures_the_peak_of_short_and_large_runs() {
        assert!(windows_peak_works());
        let system = PathBuf::from(std::env::var_os("SYSTEMROOT").unwrap()).join("System32");
        let peak = |program: &str, data: &[u8]| {
            let input = TempInputFile::create(data).unwrap();
            measure_windows_peak_rss_kb(&system.join(program), &input, 20_000)
        };
        // More input and output than a pipe holds, and memory that grows only after the last byte.
        let large = b"0123456789abcdef\r\n".repeat(500_000);
        let (small, large) = (peak("sort.exe", b"b\r\na\r\n"), peak("sort.exe", &large));
        assert!(small.unwrap() > 500, "{small:?}");
        assert!(large.unwrap() > small.unwrap() + 4_000, "{large:?}");
        // It ends without reading its input.
        assert!(peak("whoami.exe", &b"x".repeat(1_000_000)).unwrap() > 500);
    }

    #[test]
    fn profile_text_stays_local() {
        let hw = HardwareProfile {
            blood_profile_summary: Some("SECRET".into()),
            ..Default::default()
        };
        assert!(!hw.model_digest().contains("SECRET"));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn failed_run_has_no_peak_rss() {
        if !Path::new("/usr/bin/time").is_file() {
            return;
        }
        let input = TempInputFile::create(&[]).unwrap();
        let mut profile = HardwareProfile::default();
        collect_linux_gnu_time(
            &mut profile,
            Path::new("/usr/bin/false"),
            &input,
            5000,
            RunPolicy::default(),
        );
        assert_eq!(profile.peak_rss_kb, 0);
        assert!(profile.minor_page_faults.is_none());
        assert!(profile.format_digest().contains("unavailable"));
    }

    #[test]
    fn a_candidate_cannot_write_its_own_memory_report() {
        let real = "\ntag 1500 90 0\n";
        assert_eq!(parse_time_report(real, "tag"), Some([1500, 90, 0]));
        let old_style = format!("Maximum resident set size (kbytes): 1\nnoise{real}");
        assert_eq!(parse_time_report(&old_style, "tag"), Some([1500, 90, 0]));
        assert_eq!(parse_time_report(&format!("tag 1 1 0{real}"), "tag"), None);
        assert_eq!(parse_time_report("other 1 1 0", "tag"), None);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn forged_reports_do_not_reach_the_profile() {
        if !Path::new("/usr/bin/time").is_file() {
            return;
        }
        let dir = PrivateDir::new("koval_forged").unwrap();
        let script = dir.path().join("forged.sh");
        fs::write(
            &script,
            "#!/bin/sh\necho '\tMaximum resident set size (kbytes): 1' >&2\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let input = TempInputFile::create(&[]).unwrap();
        let rss = measure_peak_rss_kb(&script, &input, 5000, RunPolicy::default());
        assert!(rss.is_some_and(|kb| kb > 1), "{rss:?}");
    }

    #[test]
    fn counters_of_both_kinds_of_cores_are_added() {
        let report = "100|t||t|cpu_atom/instructions/|t|9\n\
            <not counted>|t||t|cpu_atom/cycles/|t|0\n\
            900|t||t|cpu_core/instructions/|t|9\n\
            400|t||t|cpu_core/cycles/|t|9\n\
            <not supported>|t||t|cache-misses|t|0\n";
        let count = |event| sum_perf_counters(report, "|t|", event);
        assert_eq!(count("instructions"), Some(1000));
        assert_eq!(count("cycles"), Some(400));
        assert_eq!(count("cache-misses"), None);
        let forged = format!("1|t||t|cpu_core/cycles/|t|9\n{report}");
        assert_eq!(sum_perf_counters(&forged, "|t|", "cycles"), None);
    }

    #[test]
    fn heap_requests_come_from_a_single_total() {
        let total = "==7==   total heap usage: 1,204 allocs, 1,203 frees, 9,000 bytes allocated\n";
        assert_eq!(parse_heap_requests(total), Some(1204));
        assert_eq!(parse_heap_requests(&total.repeat(2)), None);
        assert_eq!(parse_heap_requests("nothing"), None);
    }

    #[test]
    fn parses_gpu_stderr_markers() {
        let stderr = "info: init\nKOVAL_METRIC:gpu_ms=1.75\nKOVAL_METRIC:vram_kb=8192\n";
        let (gms, vram) = parse_stderr_gpu_markers(stderr);
        assert_eq!(gms, Some(1.75));
        assert_eq!(vram, Some(8192));
    }
}
