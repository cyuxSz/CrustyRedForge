#![forbid(unsafe_code)]

//! Isolation for candidate binaries: every run of untrusted code is built here, whether it is a
//! verification, a benchmark, a hardware profile or a PGO training run.
//!
//! On Linux a candidate gets `bwrap` (no network, its own process tree, empty environment, and a
//! read-only filesystem that holds the system libraries, the candidate and nothing else) and
//! `prlimit` (CPU time and memory). When `bwrap` is missing or cannot
//! start, [`sandbox_status`] says so instead of falling back silently.

use crate::contract::Language;
use crate::supervisor::DEFAULT_MAX_STDOUT_BYTES;
use crate::supervisor::{Limits, StdinSource, run_supervised};
use std::ffi::{OsStr, OsString};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// Memory a candidate may use, whichever mechanism enforces it.
const MEMORY_LIMIT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// ASan reserves terabytes of address space, so its memory is capped by the runtime itself.
const ASAN_OPTIONS: &str = "detect_leaks=0:halt_on_error=1:abort_on_error=0:hard_rss_limit_mb=2048:max_allocation_size_mb=2048";
const UBSAN_OPTIONS: &str = "halt_on_error=1:print_stacktrace=1";
/// Largest file a run may write when it is given a writable directory.
const WRITABLE_FILE_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
/// Largest file of any other run. A file that only exists in memory escapes the memory limit, so
/// this leaves just enough for tools that keep small ones.
const MEMORY_FILE_LIMIT_BYTES: u64 = 1024 * 1024;

/// Under root `bwrap` keeps every capability unless told otherwise, and the caller's terminal
/// stays reachable without a session of its own.
const BWRAP_BASE_ARGS: [&str; 14] = [
    "--cap-drop",
    "ALL",
    "--new-session",
    "--dev",
    "/dev",
    "--unshare-pid",
    "--proc",
    "/proc",
    "--unshare-net",
    "--unshare-ipc",
    "--clearenv",
    "--die-with-parent",
    "--chdir",
    "/",
];

/// The part of the host every candidate can read: programs, shared libraries and what the dynamic
/// loader needs to find them. Homes, workspaces, `/etc` and temporary files are not in it.
const SYSTEM_PATHS: [&str; 11] = [
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/etc/ld.so.cache",
    "/etc/alternatives",
    "/nix/store",
    "/gnu/store",
    "/home/linuxbrew/.linuxbrew",
];

/// Arguments that make `path` readable at the same place inside the sandbox, if it exists.
fn read_only(path: &Path) -> [OsString; 3] {
    ["--ro-bind-try".into(), path.into(), path.into()]
}

/// The root starts as an empty directory in memory, so what is not mounted does not exist.
/// Making it read-only comes last, once every mount point has been created. `/dev` is a mount of
/// its own, so it needs the same: files left there would use memory without any limit.
fn bwrap_args(readable: &[PathBuf], writable: &[&Path]) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    for path in SYSTEM_PATHS {
        args.extend(read_only(Path::new(path)));
    }
    args.extend(BWRAP_BASE_ARGS.iter().map(OsString::from));
    for path in readable {
        args.extend(read_only(path));
    }
    for dir in writable {
        args.extend(["--bind".into(), dir.into(), dir.into()]);
    }
    for dir in ["/dev", "/"] {
        args.extend(["--remount-ro".into(), dir.into()]);
    }
    args
}

/// `path` without links. Windows answers with a `\\?\` prefix that compilers and `cmd` reject as a
/// working directory, so it is taken off.
pub(crate) fn canonical(path: &Path) -> std::io::Result<PathBuf> {
    let full = path.canonicalize()?;
    Ok(match full.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(plain) if plain.as_bytes().get(1) == Some(&b':') => PathBuf::from(plain),
        _ => full,
    })
}

/// New directory inside the shared temporary one that other users cannot guess or enter, removed
/// when this value is dropped.
pub struct PrivateDir(PathBuf);

/// Text nobody can predict, new on every call.
pub(crate) fn random_tag() -> String {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u32(std::process::id());
    format!("{:016x}", hasher.finish())
}

impl PrivateDir {
    pub fn new(prefix: &str) -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", random_tag()));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(&dir)?;
        canonical(&dir).map(Self)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Commands run from `/` inside the sandbox, so every path has to be absolute.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Execution policy for untrusted candidate binaries.
#[derive(Debug, Clone, Copy)]
pub struct RunPolicy {
    /// Do not cap address space (`RLIMIT_AS`): ASan, Zig and Rattle reserve far more than they
    /// use. Memory stays capped another way: ASan by its own runtime limits, the others by
    /// `RLIMIT_DATA`.
    pub disable_as_limit: bool,
    /// Set strict halt-on-error options for Clang/GCC ASan + UBSan binaries.
    pub asan_mode: bool,
    /// Bytes of stdout accepted before the run is killed.
    pub max_stdout_bytes: usize,
}

impl Default for RunPolicy {
    fn default() -> Self {
        Self {
            disable_as_limit: false,
            asan_mode: false,
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
        }
    }
}

impl RunPolicy {
    pub fn for_gate1(language: Language, strict: bool) -> Self {
        Self {
            disable_as_limit: crate::adapters::adapter_for(language).needs_relaxed_as_limit(strict),
            asan_mode: strict && matches!(language, Language::C | Language::Cpp),
            ..Self::default()
        }
    }

    pub fn for_gate2(language: Language) -> Self {
        Self {
            disable_as_limit: crate::adapters::adapter_for(language).needs_relaxed_as_limit(false),
            ..Self::default()
        }
    }

    /// Caps stdout just above what a correct answer needs, so a runaway candidate is stopped
    /// early while a wrong but reasonable one can still be compared and shrunk.
    pub(crate) fn expecting_stdout(mut self, expected_bytes: usize) -> Self {
        self.max_stdout_bytes = expected_bytes.saturating_mul(2).saturating_add(1024 * 1024);
        self
    }
}

/// How candidates are isolated on this host.
#[derive(Debug, Clone)]
pub struct SandboxStatus {
    /// `bwrap+prlimit`, `prlimit`, `bwrap` or `none`.
    pub label: &'static str,
    /// What is missing and what that means, when isolation is not complete.
    pub warning: Option<String>,
}

impl SandboxStatus {
    pub fn require_for_candidate(
        &self,
        profile: crate::contract::SecurityProfile,
        allow_unsandboxed: bool,
    ) -> Result<(), String> {
        if profile.allow_unsafe_rust() || allow_unsandboxed || self.label.starts_with("bwrap") {
            return Ok(());
        }
        Err(format!(
            "Strict mode requires working bubblewrap for model or batch candidates. {} Install bubblewrap on Linux (sudo apt install bubblewrap) and check koval doctor. Only for trusted code, use --allow-unsandboxed or MCP allow_unsandboxed: true.",
            self.warning.as_deref().unwrap_or_default()
        ))
    }
}

struct Sandbox {
    bwrap: Option<PathBuf>,
    prlimit: Option<PathBuf>,
    nproc: bool,
    status: SandboxStatus,
}

/// Absolute path of a program of this host.
pub fn resolve_exe_path(name: &str) -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            // On Windows the file of `node` is `node.exe`.
            let mut cand = dir.join(name);
            if cfg!(windows) && cand.extension().is_none() {
                cand.set_extension("exe");
            }
            if cand.is_file() {
                return Some(std::path::absolute(&cand).unwrap_or(cand));
            }
        }
    }
    let fallback = PathBuf::from(format!("/usr/bin/{name}"));
    fallback.is_file().then_some(fallback)
}

/// Runs `/bin/true` under the wrapper: being installed does not mean it is allowed to work.
fn probe(wrapper: &Path, args: &[OsString]) -> Result<(), String> {
    let mut cmd = Command::new(wrapper);
    cmd.env_clear().args(args).args(["--", "/bin/true"]);
    match run_supervised(cmd, StdinSource::Null, true, &Limits::with_timeout(3000)) {
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => {
            let line = out.stderr.lines().next().unwrap_or("").trim().to_string();
            Err(if line.is_empty() {
                out.status.to_string()
            } else {
                line
            })
        }
        Err(e) => Err(e),
    }
}

// A tight limit must actually prevent a fork, and a small one must allow it.
// Older kernels can charge unrelated processes of the host user to this limit.
fn probe_nproc(bwrap: &Path, prlimit: &Path) -> bool {
    let can_fork = |limit| {
        let mut cmd = Command::new(bwrap);
        cmd.env_clear()
            .args(bwrap_args(&[prlimit.to_path_buf()], &[]))
            .arg("--")
            .arg(prlimit)
            .arg(format!("--nproc={limit}"))
            .args(["--", "/bin/sh", "-c", "echo ready; /bin/true & wait $!"]);
        run_supervised(cmd, StdinSource::Null, true, &Limits::with_timeout(3000))
            .ok()
            .filter(|out| out.stdout == b"ready\n")
            .map(|out| out.status.success())
    };
    can_fork(8) == Some(true) && can_fork(1) == Some(false)
}

fn detect() -> Sandbox {
    if !cfg!(target_os = "linux") {
        return Sandbox {
            bwrap: None,
            prlimit: None,
            nproc: false,
            status: SandboxStatus {
                label: "none",
                warning: Some(
                    "candidates run with a clean environment and a time limit only; network, filesystem and memory isolation need Linux with bubblewrap".into(),
                ),
            },
        };
    }
    let prlimit = resolve_exe_path("prlimit").filter(|p| probe(p, &["--cpu=5".into()]).is_ok());
    let (bwrap, problem) = match resolve_exe_path("bwrap") {
        None => (None, Some("bubblewrap is not installed".to_string())),
        Some(path) => match probe(&path, &bwrap_args(&[], &[])) {
            Ok(()) => (Some(path), None),
            Err(why) => (
                None,
                Some(format!(
                    "bubblewrap is installed but cannot start ({why}); on Ubuntu 24.04 this is usually AppArmor, see kernel.apparmor_restrict_unprivileged_userns"
                )),
            ),
        },
    };
    let (label, warning) = match (&bwrap, &prlimit) {
        (Some(_), Some(_)) => ("bwrap+prlimit", None),
        (Some(_), None) => (
            "bwrap",
            Some("prlimit is not available: candidates run without CPU or memory limits".into()),
        ),
        (None, p) => (
            if p.is_some() { "prlimit" } else { "none" },
            problem.map(|why| {
                format!("{why}: candidates can reach the network and your files; only run sources you trust")
            }),
        ),
    };
    let nproc = bwrap
        .as_deref()
        .zip(prlimit.as_deref())
        .is_some_and(|(b, p)| probe_nproc(b, p));
    Sandbox {
        nproc,
        bwrap,
        prlimit,
        status: SandboxStatus { label, warning },
    }
}

fn sandbox() -> &'static Sandbox {
    static SANDBOX: OnceLock<Sandbox> = OnceLock::new();
    SANDBOX.get_or_init(detect)
}

/// The isolation in force on this host, probed once per process.
pub fn sandbox_status() -> &'static SandboxStatus {
    &sandbox().status
}

pub(crate) fn untrusted_output(text: &str) -> String {
    let mut preview = String::from("[untrusted output] ");
    for c in text.chars().flat_map(char::escape_debug) {
        if preview.len() + c.len_utf8() > 4080 {
            preview.push_str("...[truncated]");
            break;
        }
        preview.push(c);
    }
    preview
}

/// Runs `program` with `args` under the same isolation and limits as every candidate. For modules
/// whose language needs an interpreter; a program that exits with an error is an `Err`.
/// `readable` lists the files the program needs besides itself and the system libraries. `input`
/// arrives as its standard input.
pub fn run_isolated(
    program: &Path,
    args: &[OsString],
    readable: &[&Path],
    input: &Path,
    timeout_ms: u64,
    policy: RunPolicy,
) -> Result<Vec<u8>, String> {
    let mut run = SandboxedRun::new(program, timeout_ms, policy);
    run.args = args.to_vec();
    run.readable.extend(readable.iter().map(|p| absolute(p)));
    let limits = Limits {
        max_stdout_bytes: policy.max_stdout_bytes,
        ..Limits::with_timeout(timeout_ms)
    };
    let stdin = std::fs::File::open(input).map_err(|e| format!("opening the input: {e}"))?;
    let stdin = StdinSource::Handle(stdin.into());
    let out = run_supervised(run.into_command(), stdin, true, &limits)?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(untrusted_output(&out.stderr))
    }
}

/// A command line to run isolated. `program` may be a tool that runs the candidate for us
/// (`/usr/bin/time`, `perf`): the tool goes inside the sandbox together with the candidate.
pub(crate) struct SandboxedRun<'a> {
    program: PathBuf,
    args: Vec<OsString>,
    timeout_ms: u64,
    policy: RunPolicy,
    /// Paths outside [`SYSTEM_PATHS`] the run may read; the program is always one of them.
    readable: Vec<PathBuf>,
    writable_dir: Option<&'a Path>,
    work_dir: Option<&'a Path>,
    extra_env: Vec<(&'static str, OsString)>,
}

impl<'a> SandboxedRun<'a> {
    pub(crate) fn new(program: &Path, timeout_ms: u64, policy: RunPolicy) -> Self {
        let program = absolute(program);
        Self {
            readable: vec![program.clone()],
            program,
            args: Vec::new(),
            timeout_ms,
            policy,
            writable_dir: None,
            work_dir: None,
            extra_env: Vec::new(),
        }
    }

    pub(crate) fn arg(mut self, arg: impl AsRef<OsStr>) -> Self {
        self.args.push(arg.as_ref().to_os_string());
        self
    }

    /// Lets the run read `path`, a file or a whole directory.
    pub(crate) fn readable(mut self, path: &Path) -> Self {
        self.readable.push(absolute(path));
        self
    }

    /// Passes a file as an argument and lets the run read it.
    pub(crate) fn file_arg(self, path: &Path) -> Self {
        let path = absolute(path);
        self.readable(&path).arg(path)
    }

    /// Opens one directory for writing; the rest of the filesystem stays read-only.
    pub(crate) fn writable_dir(mut self, dir: &'a Path) -> Self {
        self.writable_dir = Some(dir);
        self
    }

    /// Directory the program starts in. It must be readable or writable for the run.
    pub(crate) fn current_dir(mut self, dir: &'a Path) -> Self {
        self.work_dir = Some(dir);
        self
    }

    pub(crate) fn env(mut self, key: &'static str, value: impl AsRef<OsStr>) -> Self {
        self.extra_env.push((key, value.as_ref().to_os_string()));
        self
    }

    pub(crate) fn into_command(self) -> Command {
        self.command_with(sandbox())
    }

    fn command_with(mut self, sandbox: &Sandbox) -> Command {
        let mut env: Vec<(&str, OsString)> = vec![
            ("LC_ALL", "C".into()),
            ("LANG", "C".into()),
            ("TZ", "UTC".into()),
        ];
        if self.policy.asan_mode {
            env.push(("ASAN_OPTIONS", ASAN_OPTIONS.into()));
            env.push(("UBSAN_OPTIONS", UBSAN_OPTIONS.into()));
        }
        env.extend(self.extra_env);

        let mut argv: Vec<OsString> = Vec::new();
        if let Some(bwrap) = &sandbox.bwrap {
            argv.push(bwrap.into());
            self.readable.extend(sandbox.prlimit.clone());
            argv.extend(bwrap_args(&self.readable, self.writable_dir.as_slice()));
            if let Some(dir) = self.work_dir {
                argv.extend(["--chdir".into(), dir.into()]);
            }
            for (key, value) in &env {
                argv.extend(["--setenv".into(), key.into(), value.clone()]);
            }
            argv.push("--".into());
        }
        if let Some(prlimit) = &sandbox.prlimit {
            argv.push(prlimit.into());
            if sandbox.bwrap.is_some() && sandbox.nproc {
                // Leave room for runtime worker threads on large hosts.
                argv.push("--nproc=512".into());
            }
            let cpu_secs = self.timeout_ms.div_ceil(1000).max(2);
            argv.push(format!("--cpu={cpu_secs}").into());
            if !self.policy.disable_as_limit {
                argv.push(format!("--as={MEMORY_LIMIT_BYTES}").into());
            } else if !self.policy.asan_mode {
                argv.push(format!("--data={MEMORY_LIMIT_BYTES}").into());
            }
            let file_limit = if self.writable_dir.is_some() {
                WRITABLE_FILE_LIMIT_BYTES
            } else {
                MEMORY_FILE_LIMIT_BYTES
            };
            argv.push(format!("--fsize={file_limit}").into());
            argv.push("--".into());
        }
        argv.push(self.program.into());
        argv.extend(self.args);

        let mut words = argv.into_iter();
        let mut cmd = Command::new(words.next().unwrap_or_default());
        cmd.args(words);
        if let Some(dir) = self.work_dir
            && sandbox.bwrap.is_none()
        {
            cmd.current_dir(dir);
        }
        // The candidate must NEVER inherit host secrets (`KOVAL_API_KEY`, `GH_TOKEN`, cloud
        // credentials, `HOME`), also when there is no bwrap to clear the environment.
        cmd.env_clear().envs(env);
        #[cfg(windows)]
        if let Some(sys_root) = std::env::var_os("SYSTEMROOT") {
            cmd.env("SYSTEMROOT", sys_root);
        }
        cmd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_candidates_require_working_bubblewrap_or_opt_in() {
        use crate::contract::SecurityProfile::{Relaxed, Strict};
        for label in ["none", "prlimit", "bwrap", "bwrap+prlimit"] {
            let status = SandboxStatus {
                label,
                warning: None,
            };
            assert!(status.require_for_candidate(Relaxed, false).is_ok());
            assert!(status.require_for_candidate(Strict, true).is_ok());
            let result = status.require_for_candidate(Strict, false);
            assert_eq!(result.is_ok(), label.starts_with("bwrap"));
            if let Err(msg) = result {
                for hint in [
                    "apt install bubblewrap",
                    "--allow-unsandboxed",
                    "allow_unsandboxed: true",
                ] {
                    assert!(msg.contains(hint));
                }
            }
        }
    }

    #[test]
    fn process_limit_requires_both_isolation_and_probe() {
        for (wrapped, probed) in [(false, false), (false, true), (true, false), (true, true)] {
            let sandbox = Sandbox {
                bwrap: wrapped.then(|| PathBuf::from("bwrap")),
                prlimit: Some("prlimit".into()),
                nproc: probed,
                status: SandboxStatus {
                    label: "test",
                    warning: None,
                },
            };
            let cmd = SandboxedRun::new(Path::new("candidate"), 1000, RunPolicy::default())
                .command_with(&sandbox);
            assert_eq!(
                cmd.get_args().any(|a| a == "--nproc=512"),
                wrapped && probed
            );
        }
    }

    fn run_shell(script: &str, timeout_ms: u64) -> Result<String, String> {
        let input = PrivateDir::new("koval_shell").unwrap();
        let empty = input.path().join("input");
        std::fs::write(&empty, "").unwrap();
        run_isolated(
            Path::new("/bin/sh"),
            &["-c".into(), script.into()],
            &[],
            &empty,
            timeout_ms,
            RunPolicy::default(),
        )
        .map(|out| String::from_utf8_lossy(&out).into_owned())
    }

    #[test]
    fn a_run_has_no_privileges_terminal_or_room_in_dev() {
        if sandbox_status().label != "bwrap+prlimit" {
            return;
        }
        let script = r#"
            grep CapEff /proc/self/status
            set -- $(cat /proc/self/stat); [ "$6" = 0 ] && echo "session of the caller"
            (echo x > /dev/left) 2>/dev/null && echo "/dev can be written"
            (echo x > /dev/shm/left) 2>/dev/null && echo "/dev/shm can be written"
            echo x > /dev/null || echo "/dev/null is broken"
            ulimit -f
        "#;
        assert_eq!(
            run_shell(script, 10_000).unwrap(),
            "CapEff:\t0000000000000000\n2048\n"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_timeout_ends_everything_inside_the_sandbox() {
        if !sandbox_status().label.starts_with("bwrap") {
            return;
        }
        let alive = || {
            std::fs::read_dir("/proc").unwrap().flatten().any(|entry| {
                std::fs::read(entry.path().join("cmdline"))
                    .is_ok_and(|line| line == b"sleep\x0097.531\0")
            })
        };
        assert!(run_shell("sleep 97.531 & wait", 3_000).is_err());
        for _ in 0..50 {
            if !alive() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        panic!("a process outlived its run");
    }
}
