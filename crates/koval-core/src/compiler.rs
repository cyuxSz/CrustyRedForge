#![forbid(unsafe_code)]

use crate::contract::{Backend, Language};
use crate::supervisor::{Captured, Limits, StdinSource, run_supervised};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolchainStatus {
    pub blood_available: bool,
    pub blood_version: Option<String>,
    pub forge_available: bool,
    pub forge_version: Option<String>,
    pub cargo_available: bool,
    pub cargo_version: Option<String>,
    #[serde(default)]
    pub zig_available: bool,
    #[serde(default)]
    pub zig_version: Option<String>,
    #[serde(default)]
    pub clang_available: bool,
    #[serde(default)]
    pub clang_version: Option<String>,
    #[serde(default)]
    pub gcc_available: bool,
    #[serde(default)]
    pub gcc_version: Option<String>,
    #[serde(default)]
    pub rattle_available: bool,
    #[serde(default)]
    pub rattle_version: Option<String>,
    #[serde(default)]
    pub go_available: bool,
    #[serde(default)]
    pub go_version: Option<String>,
    pub perf_available: bool,
    pub gnu_time_available: bool,
    pub windows_rss_fallback: bool,
    /// Isolation candidates run under: `bwrap+prlimit`, `prlimit`, `bwrap` or `none`.
    #[serde(default)]
    pub sandbox: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_warning: Option<String>,
}

impl ToolchainStatus {
    pub fn detect() -> Self {
        let rattle_bin = crate::adapters::resolve_rattle_bin();
        let rattle = rattle_bin.to_string_lossy();
        // Each probe starts a process and some take a while, so they all run at once.
        let (
            blood_version,
            forge_version,
            cargo_version,
            zig_version,
            clang_version,
            gcc_version,
            rattle_version,
            go_version,
            perf_version,
            windows_rss_fallback,
        ) = std::thread::scope(|s| {
            let blood = s.spawn(|| {
                probe_version("blood", &["--no-color", "--version"])
                    .or_else(|| probe_version("blood", &["--version"]))
            });
            let forge = s.spawn(probe_forge);
            let cargo = s.spawn(|| probe_version("cargo", &["--version"]));
            let zig = s.spawn(|| probe_version("zig", &["version"]));
            let clang = s.spawn(|| probe_first_line("clang", &["--version"]));
            let gcc = s.spawn(|| probe_first_line("gcc", &["--version"]));
            let rattle = s.spawn(|| probe_first_line(&rattle, &["--version"]));
            let go = s.spawn(|| probe_version("go", &["version"]));
            let perf = s.spawn(|| probe_version("perf", &["--version"]));
            let peak = s.spawn(crate::profiler::windows_peak_works);
            let found = |probe: std::thread::ScopedJoinHandle<'_, Option<String>>| {
                probe.join().unwrap_or_default()
            };
            (
                found(blood),
                found(forge),
                found(cargo),
                found(zig),
                found(clang),
                found(gcc),
                found(rattle),
                found(go),
                found(perf),
                peak.join().unwrap_or_default(),
            )
        });
        let perf_available = perf_version.is_some();
        let gnu_time_available = Path::new("/usr/bin/time").exists();
        let sandbox = crate::sandbox::sandbox_status();

        Self {
            blood_available: blood_version.is_some(),
            blood_version,
            forge_available: forge_version.is_some(),
            forge_version,
            cargo_available: cargo_version.is_some(),
            cargo_version,
            zig_available: zig_version.is_some(),
            zig_version,
            clang_available: clang_version.is_some(),
            clang_version,
            gcc_available: gcc_version.is_some(),
            gcc_version,
            rattle_available: rattle_version.is_some(),
            rattle_version,
            go_available: go_version.is_some(),
            go_version,
            perf_available,
            gnu_time_available,
            windows_rss_fallback,
            sandbox: sandbox.label.into(),
            sandbox_warning: sandbox.warning.clone(),
        }
    }
}

fn sensitive_key(key: &std::ffi::OsStr) -> bool {
    let upper = key.to_string_lossy().to_ascii_uppercase();
    upper.starts_with("KOVAL_")
        || upper.starts_with("REDFORGE_")
        || upper.starts_with("OPENAI_")
        || upper.starts_with("ANTHROPIC_")
        || upper.starts_with("GEMINI_")
        || upper.starts_with("GOOGLE_API")
        || upper.starts_with("AWS_")
        || upper.starts_with("GH_")
        || upper.starts_with("GITHUB_")
        || upper.contains("KEY")
        || upper.contains("TOKEN")
        || upper.contains("SECRET")
        || upper.contains("PASSWORD")
        || upper.contains("PASSWD")
        || upper.contains("CREDENTIAL")
        || upper.contains("AUTH")
        || upper.contains("COOKIE")
}

pub(crate) fn strip_secret_env_vars(cmd: &mut Command) {
    for (key, _) in std::env::vars_os() {
        if sensitive_key(&key) {
            cmd.env_remove(key);
        }
    }
}

fn redact_diagnostic(input: &str, mut secrets: Vec<String>) -> String {
    // Replace longer values first so a shared prefix cannot expose the suffix.
    secrets.sort_unstable_by_key(|s| std::cmp::Reverse(s.len()));
    let mut text = input.to_owned();
    for secret in secrets {
        if !secret.is_empty() && text.contains(&secret) {
            text = text.replace(&secret, "\0");
        }
    }
    let text = text.replace('\0', "[redacted]");
    let mut result = String::new();
    for line in text.lines() {
        // Paths may contain spaces. Keep a trailing compiler message after the location.
        let path = line.match_indices(['/', '\\']).find(|&(i, _)| {
            i == 0 || !matches!(line.as_bytes()[i - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-')
        });
        if let Some((mut start, _)) = path {
            if line[..start].ends_with(':')
                && start >= 2
                && line.as_bytes()[start - 2].is_ascii_alphabetic()
            {
                start -= 2;
            }
            result.push_str(&line[..start]);
            result.push_str("[path]");
            let tail = &line[start..];
            if let Some(end) = tail.rfind(": ")
                && !tail[end..].contains(['/', '\\'])
            {
                result.push_str(&tail[end..]);
            }
        } else {
            result.push_str(line);
        }
        result.push('\n');
        if result.len() >= 4096 {
            break;
        }
    }
    result.truncate(result.floor_char_boundary(4096));
    result
}

pub fn compiler_feedback(input: &str) -> String {
    let values = std::env::vars_os()
        .filter(|(key, _)| sensitive_key(key))
        .map(|(_, value)| value.to_string_lossy().into_owned())
        .collect();
    redact_diagnostic(input, values)
}

#[cfg(target_os = "linux")]
fn limited(limit: &Path, program: &std::ffi::OsStr) -> Command {
    let mut cmd = Command::new(limit);
    cmd.args(["--data=4294967296", "--fsize=4294967296", "--"])
        .arg(program);
    cmd
}

/// `prlimit`, if it can set the limits. Raising a lower hard limit fails, and then no compiler
/// would start.
#[cfg(target_os = "linux")]
fn usable_prlimit() -> Option<&'static Path> {
    static PRLIMIT: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    PRLIMIT
        .get_or_init(|| {
            crate::sandbox::resolve_exe_path("prlimit").filter(|limit| {
                let probe = limited(limit, "/bin/true".as_ref());
                run_supervised(probe, StdinSource::Null, true, &Limits::with_timeout(3000))
                    .is_ok_and(|out| out.status.success())
            })
        })
        .as_deref()
}

pub(crate) fn compiler_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[cfg(target_os = "linux")]
    {
        if let Some(limit) = usable_prlimit() {
            return limited(limit, program.as_ref());
        }
    }
    Command::new(program)
}

pub(crate) fn run_compiler(mut cmd: Command) -> std::io::Result<Captured> {
    strip_secret_env_vars(&mut cmd);
    let limits = Limits {
        max_stdout_bytes: crate::supervisor::MAX_STDERR_BYTES,
        ..Limits::with_timeout(120_000)
    };
    run_supervised(cmd, StdinSource::Null, true, &limits).map_err(std::io::Error::other)
}

/// Unified Forge compiler probe shared between `ToolchainStatus::detect()` and `compile_rust()`.
pub fn probe_forge() -> Option<String> {
    probe_version("forge", &["--forge-version"])
        .or_else(|| probe_version("forge", &["--version"]))
        .or_else(|| probe_version("rforge", &["--forge-version"]))
}

fn probe_first_line(bin: &str, args: &[&str]) -> Option<String> {
    probe_version(bin, args).map(|s| s.lines().next().unwrap_or(&s).trim().to_string())
}

fn probe_version(bin: &str, args: &[&str]) -> Option<String> {
    let mut cmd = compiler_command(bin);
    cmd.env("NO_COLOR", "1").args(args);
    let out = run_compiler(cmd).ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return Some(s);
        }
        let err = out.stderr.trim().to_string();
        if !err.is_empty() {
            return Some(err);
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileArtifact {
    pub work_dir: PathBuf,
    pub binary_path: PathBuf,
    /// Optional separate safety/sanitizer binary for Gate 1 (e.g., C/C++ ASan+UBSan or Zig ReleaseSafe)
    /// while `binary_path` holds the optimized release binary benchmarked in Gate 2.
    #[serde(default)]
    pub gate1_binary_path: Option<PathBuf>,
    pub compile_ms: f64,
    pub binary_bytes: u64,
    pub compiler_used: String,
    pub diagnostics: String,
    pub budget_warnings: Vec<String>,
    #[serde(default)]
    pub warning_count: u32,
    #[serde(default)]
    pub safety_guarantee: String,
}

impl CompileArtifact {
    /// Returns the binary that Gate 1 should execute (sanitizer/ReleaseSafe build when present).
    pub fn gate1_binary(&self) -> &Path {
        self.gate1_binary_path
            .as_deref()
            .unwrap_or(&self.binary_path)
    }
}

/// Summary of reclaimed build directories and stale `.shared_target` artifacts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CleanReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    pub removed_dirs: usize,
    pub removed_files: usize,
    pub reclaimed_bytes: u64,
}

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Compiler `{compiler}` failed:\n{stderr}")]
    BuildFailed { compiler: String, stderr: String },
    #[error("Expected binary not found at {0}")]
    MissingBinary(PathBuf),
}

pub fn compile_candidate(
    work_dir: &Path,
    crate_name: &str,
    language: Language,
    backend: Backend,
    source_code: &str,
    use_forge_if_available: bool,
) -> Result<CompileArtifact, CompileError> {
    compile_candidate_with_safety(
        work_dir,
        crate_name,
        language,
        backend,
        source_code,
        use_forge_if_available,
        false,
    )
}

/// Compiles a candidate with explicit control over whether `unsafe` / relaxed mode is permitted.
pub fn compile_candidate_with_safety(
    work_dir: &Path,
    crate_name: &str,
    language: Language,
    backend: Backend,
    source_code: &str,
    use_forge_if_available: bool,
    allow_unsafe: bool,
) -> Result<CompileArtifact, CompileError> {
    let mut tc = ToolchainStatus::detect();
    tc.forge_available = use_forge_if_available;
    compile_candidate_with_toolchain(
        work_dir,
        crate_name,
        language,
        backend,
        source_code,
        &tc,
        allow_unsafe,
    )
}

/// Compiles a candidate through its registered `LanguageAdapter` using an already-probed `ToolchainStatus`.
#[allow(clippy::too_many_arguments)]
pub fn compile_candidate_with_toolchain(
    work_dir: &Path,
    crate_name: &str,
    language: Language,
    backend: Backend,
    source_code: &str,
    tc: &ToolchainStatus,
    allow_unsafe: bool,
) -> Result<CompileArtifact, CompileError> {
    // Compilers run inside `work_dir`, so a relative path would be resolved twice: the output
    // would be looked for in `work_dir/work_dir`. Adapters always get an absolute one.
    let abs_dir = std::path::absolute(work_dir)?;
    fs::create_dir_all(abs_dir.join("src"))?;
    let mut artifact = crate::adapters::adapter_for(language).compile(
        &abs_dir,
        crate_name,
        backend,
        source_code,
        tc,
        allow_unsafe,
    )?;
    // Callers match this against the path they passed in when they decide what to delete.
    artifact.work_dir = work_dir.to_path_buf();
    Ok(artifact)
}

/// Removes directories of losing candidates after a generation completes, keeping only
/// directories referenced by the winning beam.
pub fn cleanup_losing_candidates(candidate_dirs: &[PathBuf], keep_dirs: &[PathBuf]) {
    for dir in candidate_dirs {
        let should_keep = keep_dirs.iter().any(|k| k == dir);
        if !should_keep && dir.exists() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

fn parse_gen_prefix(name: &str, prefix: &str) -> Option<u32> {
    let rest = name.strip_prefix(prefix)?;
    let end = rest.find('_')?;
    rest[..end].parse::<u32>().ok()
}

fn crate_prefix_from_dir(dir: &Path) -> Option<String> {
    let name = dir.file_name()?.to_str()?;
    // gen_<G>_<ID>_r<A> -> rf_g<G>_<id_lower>
    let rest = name.strip_prefix("gen_")?;
    let mut parts = rest.split('_');
    let gen_num = parts.next()?;
    let id = parts.next()?;
    Some(format!("rf_g{gen_num}_{}", id.to_ascii_lowercase()))
}

/// Sliding-window rolling garbage collector for multi-generation (`--persistent`) workspaces.
/// Keeps:
/// 1. Original user source files (never touched) and `baseline/`.
/// 2. Any directory listed in `keep_dirs` (active beam + `best_for_output_lang`).
/// 3. Recent generations within `[current_gen - keep_window ..= current_gen]` (default `keep_window = 2`).
///
/// Also sweeps stale candidate binaries & dep files (`rf_g<G>_*`) inside `.shared_target/release{,/deps}`
/// while keeping compiled std/dependency caches warm so disk usage stays bounded.
pub fn gc_stale_workspace_artifacts(
    workspace_dir: &Path,
    current_gen: u32,
    keep_window: u32,
    keep_dirs: &[PathBuf],
) -> CleanReport {
    let mut report = CleanReport::default();
    if !workspace_dir.exists() {
        return report;
    }

    let keep_crates: Vec<String> = keep_dirs
        .iter()
        .filter_map(|p| crate_prefix_from_dir(p))
        .collect();

    // 1. Reclaim stale `gen_<G>_*` candidate directories older than `keep_window`
    if let Ok(entries) = fs::read_dir(workspace_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(g) = parse_gen_prefix(name, "gen_")
                && g.saturating_add(keep_window) < current_gen
                && !keep_dirs.iter().any(|k| k == &path)
            {
                let sz = dir_size_bytes(&path);
                if fs::remove_dir_all(&path).is_ok() {
                    report.removed_dirs += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }

    // 2. Sweep stale candidate artifacts (`rf_g<G>_*`) inside `.shared_target/release` & `deps`
    let shared_release = workspace_dir.join(".shared_target").join("release");
    for scan_dir in [shared_release.clone(), shared_release.join("deps")] {
        let Ok(entries) = fs::read_dir(&scan_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(g) = parse_gen_prefix(name, "rf_g")
                && g.saturating_add(keep_window) < current_gen
                && !keep_crates.iter().any(|kp| name.starts_with(kp))
            {
                let sz = dir_size_bytes(&path);
                let ok = if path.is_dir() {
                    fs::remove_dir_all(&path).is_ok()
                } else {
                    fs::remove_file(&path).is_ok()
                };
                if ok {
                    report.removed_files += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }

    // 3. Evict orphaned Blood v0.0.23+ workspace stores inside the scoped Blood cache whose origin dir no longer exists
    let blood_cache_root = blood_cache_dir_for_workspace(workspace_dir);
    let blood_ws_cache = blood_cache_root.join("v1").join("ws");
    let blood_locks = blood_cache_root.join("v1").join("locks");
    if let Ok(entries) = fs::read_dir(&blood_ws_cache) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let origin_file = path.join("origin");
            let is_orphan = match fs::read_to_string(&origin_file) {
                Ok(raw) => match serde_json::from_str::<serde_json::Value>(&raw) {
                    Ok(val) => val
                        .get("physical_path")
                        .and_then(|v| v.as_str())
                        .is_some_and(|p| !Path::new(p).exists()),
                    Err(_) => false,
                },
                Err(_) => false,
            };
            if is_orphan {
                let sz = dir_size_bytes(&path);
                if fs::remove_dir_all(&path).is_ok() {
                    report.removed_dirs += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                    if let Some(key) = path.file_name().and_then(|n| n.to_str()) {
                        let lock_file = blood_locks.join(format!("{key}.lock"));
                        if lock_file.exists() && fs::remove_file(&lock_file).is_ok() {
                            report.removed_files += 1;
                        }
                    }
                }
            }
        }
    }

    report
}

fn clean_blood_cache_dir(cache_path: &Path, keep_shared_cache: bool, report: &mut CleanReport) {
    if !cache_path.exists() || cache_path.is_symlink() {
        return;
    }
    if !keep_shared_cache {
        let sz = dir_size_bytes(cache_path);
        if fs::remove_dir_all(cache_path).is_ok() {
            report.removed_dirs += 1;
            report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
        }
    } else {
        // Sweep Blood v0.0.23+ ephemeral workspace stores while keeping shared `v1/pkgs` cache
        let v1 = cache_path.join("v1");
        if v1.is_symlink() {
            return;
        }
        for sub_name in ["ws", "locks", "bin-id"] {
            let sub = v1.join(sub_name);
            if sub.exists() {
                let sz = dir_size_bytes(&sub);
                if fs::remove_dir_all(&sub).is_ok() {
                    report.removed_dirs += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }
}

const WORKSPACE_MARKER: &str = ".koval-workspace";

/// Keep the handle alive for the whole run. Unlinking the file would allow a second lock.
#[must_use]
pub struct WorkspaceLock {
    files: Vec<fs::File>,
}

/// A process being started copies every open file for a moment, and closing ours would leave the
/// lock with that copy. Unlocking releases it for both.
impl Drop for WorkspaceLock {
    fn drop(&mut self) {
        for file in &self.files {
            let _ = file.unlock();
        }
    }
}

const WORKSPACE_LOCK: &str = ".koval.lock";

pub fn lock_workspace(path: &Path) -> Result<WorkspaceLock, String> {
    lock_with(path, |file| {
        file.try_lock().map_err(|err| match err {
            fs::TryLockError::WouldBlock => {
                format!("workspace {} is already in use", path.display())
            }
            fs::TryLockError::Error(e) => lock_failure(path, &e),
        })
    })
}

/// Waits for its turn. For short jobs that several clients send to the same folder.
pub fn wait_for_workspace(path: &Path) -> Result<WorkspaceLock, String> {
    lock_with(path, |file| file.lock().map_err(|e| lock_failure(path, &e)))
}

/// Also takes the lock of earlier versions in the folders that one of them may be using.
fn lock_with(
    path: &Path,
    take: impl Fn(&fs::File) -> Result<(), String>,
) -> Result<WorkspaceLock, String> {
    init_workspace(path).map_err(|e| lock_failure(path, &e))?;
    let old_name = path
        .file_name()
        .is_some_and(|name| name.to_string_lossy().starts_with(".redforge_"));
    let shared = old_name
        || [
            crate::legacy::WORKSPACE_MARKER,
            crate::legacy::WORKSPACE_LOCK,
        ]
        .iter()
        .any(|name| path.join(name).exists());
    let mut lock = WorkspaceLock { files: Vec::new() };
    for name in [
        Some(WORKSPACE_LOCK),
        shared.then_some(crate::legacy::WORKSPACE_LOCK),
    ]
    .into_iter()
    .flatten()
    {
        let file = open_lock(path, name)?;
        take(&file)?;
        lock.files.push(file);
    }
    Ok(lock)
}

fn lock_failure(path: &Path, error: &std::io::Error) -> String {
    format!("cannot lock workspace {}: {error}", path.display())
}

fn open_lock(path: &Path, name: &str) -> Result<fs::File, String> {
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.join(name))
        .map_err(|e| lock_failure(path, &e))
}

/// Whether a run of this version or an earlier one holds this folder now. Never creates the lock.
fn is_in_use(path: &Path) -> bool {
    [WORKSPACE_LOCK, crate::legacy::WORKSPACE_LOCK]
        .iter()
        .any(|name| {
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(path.join(name))
                .is_ok_and(|file| match file.try_lock() {
                    Ok(()) => {
                        drop(WorkspaceLock { files: vec![file] });
                        false
                    }
                    Err(error) => matches!(error, fs::TryLockError::WouldBlock),
                })
        })
}

/// Creates the workspace and marks it as safe to clean. A folder that already held something else
/// is used without the mark, because `clean` could not tell its contents from ours.
pub fn init_workspace(path: &Path) -> std::io::Result<()> {
    fs::create_dir_all(path)?;
    if !can_clean(path) && fs::read_dir(path)?.next().is_some() {
        return Ok(());
    }
    let marker = path.join(WORKSPACE_MARKER);
    if marker.symlink_metadata().is_ok_and(|m| m.is_file()) {
        return Ok(());
    }
    match fs::File::create_new(&marker) {
        // Another run may have marked the same folder just now.
        Err(_) if marker.symlink_metadata().is_ok_and(|m| m.is_file()) => Ok(()),
        created => created.map(|_| ()),
    }
}

fn can_clean(path: &Path) -> bool {
    if path.is_symlink() {
        return false;
    }
    let marked = |name: &str| {
        path.join(name)
            .symlink_metadata()
            .is_ok_and(|m| m.is_file())
    };
    if marked(WORKSPACE_MARKER) || marked(crate::legacy::WORKSPACE_MARKER) {
        return true;
    }
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            [".koval_", ".redforge_"].iter().any(|prefix| {
                name.strip_prefix(prefix)
                    .is_some_and(|rest| rest == "tmp" || rest.ends_with("_tmp"))
            })
        })
}

/// Safe standalone cleaner for `koval clean`: removes temporary build/candidate directories
/// inside `workspace_dir` without ever touching original user source files or SQLite `.db` files.
pub fn clean_workspace(workspace_dir: &Path, keep_shared_cache: bool) -> CleanReport {
    let mut report = CleanReport::default();
    if !workspace_dir.is_symlink() && !workspace_dir.exists() {
        // A workspace that is gone has no marker, but its Blood cache can be somewhere else.
        for cache in blood_cache_dirs(workspace_dir) {
            clean_blood_cache_dir(&cache, keep_shared_cache, &mut report);
        }
        return report;
    }
    if !can_clean(workspace_dir) {
        report.warning = Some(format!(
            "Skipped {}: no regular {WORKSPACE_MARKER} marker in a Koval workspace. Nothing removed.",
            workspace_dir.display()
        ));
        return report;
    }
    let _lock = match lock_workspace(workspace_dir) {
        Ok(lock) => lock,
        Err(reason) => {
            report.warning = Some(reason);
            return report;
        }
    };

    let mut cleaned_inline_blood_cache = false;
    if let Ok(entries) = fs::read_dir(workspace_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if path.is_symlink() {
                continue;
            }
            if name == ".shared_target" {
                if !keep_shared_cache {
                    let sz = dir_size_bytes(&path);
                    if fs::remove_dir_all(&path).is_ok() {
                        report.removed_dirs += 1;
                        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                    }
                } else {
                    // Only remove ephemeral candidate binaries/deps while preserving shared dependency cache
                    let rel = path.join("release");
                    if rel.is_symlink() {
                        continue;
                    }
                    for sub in [rel.clone(), rel.join("deps")] {
                        if sub.is_symlink() {
                            continue;
                        }
                        if let Ok(sub_entries) = fs::read_dir(&sub) {
                            for se in sub_entries.flatten() {
                                let sp = se.path();
                                let Some(sn) = sp.file_name().and_then(|n| n.to_str()) else {
                                    continue;
                                };
                                if sn.starts_with("rf_g")
                                    || sn.starts_with("rf_arena_")
                                    || sn.starts_with("mcp_cand_")
                                    || sn.starts_with("eval_")
                                {
                                    let sz = dir_size_bytes(&sp);
                                    let ok = if sp.is_dir() {
                                        fs::remove_dir_all(&sp).is_ok()
                                    } else {
                                        fs::remove_file(&sp).is_ok()
                                    };
                                    if ok {
                                        if sp.is_dir() {
                                            report.removed_dirs += 1;
                                        } else {
                                            report.removed_files += 1;
                                        }
                                        report.reclaimed_bytes =
                                            report.reclaimed_bytes.saturating_add(sz);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if name == ".blood_cache" {
                clean_blood_cache_dir(&path, keep_shared_cache, &mut report);
                cleaned_inline_blood_cache = true;
                continue;
            }
            if path.is_dir()
                && (name.starts_with("gen_")
                    || name.starts_with("g25_")
                    || name.starts_with("arena_")
                    || name == "baseline"
                    || name.starts_with("baseline_")
                    || name.starts_with("cand_")
                    || name.starts_with("evolve_")
                    || name == "candidate")
            {
                if is_in_use(&path) {
                    report.warning = Some(format!("Kept {}: a run is using it.", path.display()));
                    continue;
                }
                let sz = dir_size_bytes(&path);
                if fs::remove_dir_all(&path).is_ok() {
                    report.removed_dirs += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }

    // Also sweep the external Blood v0.0.23+ cache when `workspace_dir` lives inside a git checkout.
    for cache in blood_cache_dirs(workspace_dir) {
        if !cleaned_inline_blood_cache || cache != workspace_dir.join(".blood_cache") {
            clean_blood_cache_dir(&cache, keep_shared_cache, &mut report);
        }
    }

    report
}

fn resolve_shared_target_dir(work_dir: &Path) -> Result<PathBuf, std::io::Error> {
    let parent = work_dir.parent().unwrap_or(work_dir);
    let target_dir = parent.join(".shared_target");
    fs::create_dir_all(&target_dir)?;
    Ok(fs::canonicalize(&target_dir).unwrap_or(target_dir))
}

fn path_is_inside_git_checkout(dir: &Path) -> bool {
    let abs = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(dir))
            .unwrap_or_else(|_| dir.to_path_buf())
    };
    let canonical = fs::canonicalize(&abs).unwrap_or(abs);
    canonical.ancestors().any(|anc| anc.join(".git").exists())
}

fn account_cache_dir() -> Option<PathBuf> {
    let var = |name| std::env::var_os(name).map(PathBuf::from);
    let dir = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else {
        var("XDG_CACHE_HOME").or_else(|| Some(var("HOME")?.join(".cache")))
    };
    dir.filter(|dir| dir.is_absolute() && !path_is_inside_git_checkout(dir))
}

fn fnv1a_64_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x00000100000001b3);
    }
    h
}

/// Computes the isolated Blood v0.0.23+ cache directory for a workspace root.
/// Blood v0.0.24 rejects `BLOOD_CACHE_DIR` inside any git checkout, so workspaces inside a repo
/// automatically map to a workspace-hashed directory in the cache of this account. The shared
/// temporary directory is the last resort: other users could create that folder first.
/// The cache of an earlier version keeps being used while it is the only one there.
pub(crate) fn blood_cache_dir_for_workspace(workspace_dir: &Path) -> PathBuf {
    let dirs = blood_cache_dirs(workspace_dir);
    let existing = dirs.iter().find(|dir| dir.is_dir());
    existing.unwrap_or(&dirs[0]).clone()
}

/// Every place where the cache of a workspace can be, the current one first.
fn blood_cache_dirs(workspace_dir: &Path) -> Vec<PathBuf> {
    let abs = if workspace_dir.is_absolute() {
        workspace_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(workspace_dir))
            .unwrap_or_else(|_| workspace_dir.to_path_buf())
    };
    let canonical = fs::canonicalize(&abs).unwrap_or(abs);
    if path_is_inside_git_checkout(&canonical) {
        let key = fnv1a_64_str(&canonical.to_string_lossy());
        let parent = account_cache_dir().unwrap_or_else(std::env::temp_dir);
        ["koval", "redforge"]
            .map(|name| parent.join(format!("{name}_blood_cache_{key:016x}")))
            .into()
    } else {
        vec![canonical.join(".blood_cache")]
    }
}

/// Resolves and creates the workspace-scoped Blood v0.0.23+ cache directory so ephemeral
/// candidate compilations never leak workspace stores into `$HOME/.cache/blood/v1/ws/` and
/// never violate Blood v0.0.24's outside-git-checkout requirement.
pub(crate) fn resolve_blood_cache_dir(work_dir: &Path) -> Result<PathBuf, std::io::Error> {
    let parent = work_dir.parent().unwrap_or(work_dir);
    let cache_dir = blood_cache_dir_for_workspace(parent);
    fs::create_dir_all(&cache_dir)?;
    Ok(fs::canonicalize(&cache_dir).unwrap_or(cache_dir))
}

pub(crate) fn compile_rust_internal(
    work_dir: &Path,
    crate_name: &str,
    backend: Backend,
    source_code: &str,
    forge_available: bool,
    allow_unsafe_rust: bool,
) -> Result<CompileArtifact, CompileError> {
    // Empty `[workspace]` isolates the generated candidate from any parent Cargo workspace.
    let cargo_toml = format!(
        "[workspace]\n\n[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\nlto = \"thin\"\ncodegen-units = 1\nstrip = true\n"
    );
    fs::write(work_dir.join("Cargo.toml"), cargo_toml)?;
    fs::write(work_dir.join("src/main.rs"), source_code)?;

    let shared_target_dir = resolve_shared_target_dir(work_dir)?;

    let (bin, args, label) = match (backend, forge_available) {
        (Backend::Forge, true) => (
            "forge",
            vec!["build", "--release"],
            "forge-native".to_string(),
        ),
        (Backend::Llvm, true) => (
            "forge",
            vec!["build", "--release", "--llvm"],
            "forge-llvm".to_string(),
        ),
        _ => (
            "cargo",
            vec!["build", "--release"],
            "cargo-llvm".to_string(),
        ),
    };

    let t0 = Instant::now();
    let mut cmd = compiler_command(bin);
    cmd.current_dir(work_dir)
        .args(&args)
        .env("CARGO_TARGET_DIR", &shared_target_dir)
        .env("FORGE_STORE_INCREMENTAL", "1");
    if !allow_unsafe_rust {
        let rustflags = match std::env::var("RUSTFLAGS") {
            Ok(existing) if !existing.trim().is_empty() => {
                format!("{existing} -F unsafe-code")
            }
            _ => "-F unsafe-code".to_string(),
        };
        cmd.env("RUSTFLAGS", rustflags);
    }

    let output = run_compiler(cmd)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !output.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: label,
            stderr: format!(
                "{}{}",
                long_path_hint(&output.stderr),
                truncate_stderr(&output.stderr, 2500)
            ),
        });
    }

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let shared_bin = shared_target_dir
        .join("release")
        .join(format!("{crate_name}{exe_suffix}"));
    let local_bin = work_dir
        .join("target")
        .join("release")
        .join(format!("{crate_name}{exe_suffix}"));

    let binary_path = if shared_bin.exists() {
        shared_bin
    } else if local_bin.exists() {
        local_bin
    } else {
        return Err(CompileError::MissingBinary(shared_bin));
    };
    let binary_bytes = fs::metadata(&binary_path)?.len();

    let stderr_text = output.stderr;
    let warning_count = count_compiler_warnings(&stderr_text);

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path,
        gate1_binary_path: None,
        compile_ms,
        binary_bytes,
        compiler_used: label,
        diagnostics: truncate_stderr(&stderr_text, 800),
        budget_warnings: Vec::new(),
        warning_count,
        safety_guarantee: String::new(),
    })
}

/// Reads the namespace a Blood source declares. It ends up inside `package.blood`, next to the
/// capability lock, so only a plain dotted name is accepted: anything else could add fields there.
fn detect_blood_namespace(source_code: &str) -> Result<Option<String>, CompileError> {
    for line in source_code.lines() {
        let Some(rest) = line.trim().strip_prefix("namespace ") else {
            continue;
        };
        let ns = rest.split("//").next().unwrap_or("");
        let ns = ns.trim().trim_end_matches(';').trim_end();
        let valid = ns.len() <= 128
            && ns.split('.').all(|part| {
                let mut chars = part.chars();
                chars
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
            });
        return if valid {
            Ok(Some(ns.to_string()))
        } else {
            Err(CompileError::BuildFailed {
                compiler: "blood-policy".into(),
                stderr: "invalid namespace: expected dotted identifiers such as `my_kernel` or `my.kernel`".into(),
            })
        };
    }
    Ok(None)
}

fn format_blood_compiler_label(blood_version: Option<&str>) -> String {
    if let Some(raw) = blood_version {
        for tok in raw.split_whitespace() {
            let clean = tok.trim_start_matches('v');
            if clean.chars().next().is_some_and(|c| c.is_ascii_digit()) && clean.contains('.') {
                return format!("blood-{clean}");
            }
        }
    }
    "blood".to_string()
}

pub(crate) fn compile_blood_internal(
    work_dir: &Path,
    pkg_name: &str,
    source_code: &str,
    blood_version: Option<&str>,
) -> Result<CompileArtifact, CompileError> {
    let safe_pkg = pkg_name.replace('-', "_");
    let (namespace, final_source) = match detect_blood_namespace(source_code)? {
        Some(ns) => (ns, source_code.to_string()),
        None => (
            safe_pkg.clone(),
            format!("namespace {safe_pkg}\n\n{source_code}"),
        ),
    };

    // Compiler-enforced Blood v0.0.24 capability sandbox: ONLY `.Stdio` allowed (zero Fs/Net/Process/Env/Clock/Random/Db/FFI).
    let package_blood = format!(
        "Package {{\n    name: \"{safe_pkg}\"\n    version: \"0.1.0\"\n    src: \"src\"\n    entry: \"{namespace}.main\"\n    caps: [.Stdio]\n    test_caps: []\n}}\n"
    );
    fs::write(work_dir.join("package.blood"), package_blood)?;
    fs::write(work_dir.join("src/main.blood"), final_source)?;

    let blood_cache_dir = resolve_blood_cache_dir(work_dir)?;
    let t0 = Instant::now();

    // Gate 0: Sub-second incremental type, ownership, capability, effect, and @budget check
    let mut check_cmd = compiler_command("blood");
    check_cmd
        .current_dir(work_dir)
        .env("BLOOD_CACHE_DIR", &blood_cache_dir)
        .env("BLOOD_CACHE_MAX_GB", "2")
        .env("NO_COLOR", "1")
        .args(["--no-color", "check"]);
    let check_out = run_compiler(check_cmd)?;

    let check_diag = format!(
        "{}\n{}",
        String::from_utf8_lossy(&check_out.stdout),
        check_out.stderr
    );

    if !check_out.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: "blood-check".into(),
            stderr: truncate_stderr(&check_diag, 2500),
        });
    }

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let out_name = format!("{safe_pkg}{exe_suffix}");

    // Native release build with thin LTO
    let mut build_cmd = compiler_command("blood");
    build_cmd
        .current_dir(work_dir)
        .env("BLOOD_CACHE_DIR", &blood_cache_dir)
        .env("BLOOD_CACHE_MAX_GB", "2")
        .env("NO_COLOR", "1")
        .args([
            "--no-color",
            "build",
            "--release",
            "--lto=thin",
            "-o",
            &out_name,
        ]);
    let build_out = run_compiler(build_cmd)?;

    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let build_diag = format!(
        "{}\n{}",
        String::from_utf8_lossy(&build_out.stdout),
        build_out.stderr
    );

    if !build_out.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: "blood-release".into(),
            stderr: truncate_stderr(&build_diag, 2500),
        });
    }

    let candidates = [
        work_dir.join(&out_name),
        work_dir.join("build").join("release").join(&out_name),
        work_dir.join("target").join("release").join(&out_name),
        work_dir.join(format!("{pkg_name}{exe_suffix}")),
    ];
    let binary_path = candidates
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| CompileError::MissingBinary(work_dir.join(&out_name)))?;

    let binary_bytes = fs::metadata(&binary_path)?.len();
    let combined_diag = format!("{check_diag}\n{build_diag}");
    let budget_warnings = extract_blood_budget_warnings(&combined_diag);
    let warning_count = count_compiler_warnings(&combined_diag);

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path,
        gate1_binary_path: None,
        compile_ms,
        binary_bytes,
        compiler_used: format_blood_compiler_label(blood_version),
        diagnostics: truncate_stderr(&combined_diag, 800),
        budget_warnings,
        warning_count,
        safety_guarantee: String::new(),
    })
}

const WARN_SWAR_LO: u64 = 0x0101_0101_0101_0101;
const WARN_SWAR_HI: u64 = 0x8080_8080_8080_8080;
const WARN_SWAR_W: u64 = WARN_SWAR_LO * (b'w' as u64);

#[inline(always)]
fn warn_swar_eq(word: u64, mask: u64) -> u64 {
    let x = word ^ mask;
    x.wrapping_sub(WARN_SWAR_LO) & !x & WARN_SWAR_HI
}

#[inline(always)]
fn warn_find_byte(bytes: &[u8], start: usize, needle: u8) -> usize {
    let n = bytes.len();
    let mask = WARN_SWAR_LO.wrapping_mul(needle as u64);
    let mut i = start;
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let m = warn_swar_eq(w, mask);
        if m != 0 {
            return i + ((m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < n && bytes[i] != needle {
        i += 1;
    }
    i
}

#[inline(always)]
fn warn_find_w_32(bytes: &[u8], start: usize, limit: usize) -> usize {
    let mut i = start;
    while i + 32 <= limit {
        let w0 = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let w1 = u64::from_le_bytes([
            bytes[i + 8],
            bytes[i + 9],
            bytes[i + 10],
            bytes[i + 11],
            bytes[i + 12],
            bytes[i + 13],
            bytes[i + 14],
            bytes[i + 15],
        ]);
        let w2 = u64::from_le_bytes([
            bytes[i + 16],
            bytes[i + 17],
            bytes[i + 18],
            bytes[i + 19],
            bytes[i + 20],
            bytes[i + 21],
            bytes[i + 22],
            bytes[i + 23],
        ]);
        let w3 = u64::from_le_bytes([
            bytes[i + 24],
            bytes[i + 25],
            bytes[i + 26],
            bytes[i + 27],
            bytes[i + 28],
            bytes[i + 29],
            bytes[i + 30],
            bytes[i + 31],
        ]);
        let m0 = warn_swar_eq(w0, WARN_SWAR_W);
        let m1 = warn_swar_eq(w1, WARN_SWAR_W);
        let m2 = warn_swar_eq(w2, WARN_SWAR_W);
        let m3 = warn_swar_eq(w3, WARN_SWAR_W);
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                return i + ((m0.trailing_zeros() >> 3) as usize);
            }
            if m1 != 0 {
                return i + 8 + ((m1.trailing_zeros() >> 3) as usize);
            }
            if m2 != 0 {
                return i + 16 + ((m2.trailing_zeros() >> 3) as usize);
            }
            return i + 24 + ((m3.trailing_zeros() >> 3) as usize);
        }
        i += 32;
    }
    while i + 8 <= limit {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let m = warn_swar_eq(w, WARN_SWAR_W);
        if m != 0 {
            return i + ((m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < limit && bytes[i] != b'w' {
        i += 1;
    }
    i
}

#[inline(always)]
fn warn_contains(hay: &[u8], needle: &[u8]) -> bool {
    let nlen = needle.len();
    if hay.len() < nlen {
        return false;
    }
    let first = needle[0];
    let limit = hay.len() - nlen + 1;
    let mut pos = 0;
    while pos < limit {
        let idx = warn_find_byte(hay, pos, first);
        if idx >= limit {
            return false;
        }
        if &hay[idx..idx + nlen] == needle {
            return true;
        }
        pos = idx + 1;
    }
    false
}

#[inline(always)]
fn is_prefix_whitespace(diagnostics: &str, ls: usize, hit: usize) -> bool {
    let bytes = diagnostics.as_bytes();
    let mut k = ls;
    while k < hit {
        let b = bytes[k];
        if matches!(b, b' ' | b'\t' | b'\r' | 0x0B | 0x0C) {
            k += 1;
        } else if b >= 0x80 {
            return diagnostics[k..hit].trim_start().is_empty();
        } else {
            return false;
        }
    }
    true
}

/// Counts actionable compiler warning lines across Rust, Blood, Zig, Clang, and GCC
/// (ignoring Cargo's trailing summary line `generated N warning(s)`).
///
/// Dogfooded via `koval arena` (v1.4.0, 7.16× faster in `#![forbid(unsafe_code)]` Rust):
/// scans diagnostics in 32-byte SWAR chunks anchored on `b'w'` so non-warning lines are
/// never split or scanned twice, while preserving exact UTF-8 `trim_start()` semantics.
pub fn count_compiler_warnings(diagnostics: &str) -> u32 {
    let bytes = diagnostics.as_bytes();
    let n = bytes.len();
    if n < 8 {
        return 0;
    }
    let mut count: u32 = 0;
    let mut pos: usize = 0;
    let limit = n - 7;

    while pos < limit {
        let hit = warn_find_w_32(bytes, pos, limit);
        if hit >= limit {
            break;
        }
        let b7 = bytes[hit + 7];
        if (b7 == b':' || b7 == b'[') && &bytes[hit + 1..hit + 7] == b"arning" {
            let mut ls = hit;
            while ls > 0 && bytes[ls - 1] != b'\n' {
                ls -= 1;
            }
            let is_colon_warn =
                b7 == b':' && hit >= ls + 2 && bytes[hit - 1] == b' ' && bytes[hit - 2] == b':';
            let is_valid_hit = is_colon_warn || is_prefix_whitespace(diagnostics, ls, hit);

            if is_valid_hit {
                let nl = warn_find_byte(bytes, hit + 8, b'\n');
                let mut le = nl;
                if le > ls && bytes[le - 1] == b'\r' {
                    le -= 1;
                }
                let trimmed = diagnostics[ls..le].trim_start().as_bytes();
                let is_summary =
                    warn_contains(trimmed, b"generated ") && warn_contains(trimmed, b" warning");
                let is_blood_cache_note =
                    warn_contains(trimmed, b"for the workspace store; default stores live");
                if !is_summary && !is_blood_cache_note {
                    count += 1;
                }
                pos = if nl < n { nl + 1 } else { n };
                continue;
            }
        }
        pos = hit + 1;
    }
    count
}

pub fn extract_blood_budget_warnings(diagnostics: &str) -> Vec<String> {
    diagnostics
        .lines()
        .map(str::trim)
        .filter(|line| {
            let low = line.to_lowercase();
            low.contains("@budget") || low.contains("budget") || low.contains("alloc")
        })
        .take(6)
        .map(|s| s.to_string())
        .collect()
}

/// The linker of Windows says that `.obj` is missing when a path is too long for it.
pub(crate) fn long_path_hint(stderr: &str) -> &'static str {
    if stderr.contains("LNK1181") && stderr.contains("'.obj'") {
        "the folder has too long a path for the linker of Windows, use a shorter one\n"
    } else {
        ""
    }
}

pub(crate) fn truncate_stderr(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("\n...[truncated]");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiler_feedback_hides_paths_and_secrets_within_four_kib() {
        let msg = format!(
            "error: private-value\n --> /home/person/a.rs:1:2\nC:\\some dir\\file.c: error: bad type\n{}",
            "é".repeat(4096)
        );
        let clean = redact_diagnostic(&msg, vec!["private-value".into()]);
        assert!(clean.contains("bad type") && clean.len() <= 4096);
        for hidden in ["private-value", "person", "some dir", "file.c"] {
            assert!(!clean.contains(hidden));
        }
    }

    #[cfg(unix)]
    #[test]
    fn compiler_output_is_bounded_and_workdir_is_preserved() {
        let temp = crate::sandbox::PrivateDir::new("compiler").unwrap();
        let mut cmd = compiler_command("sh");
        #[cfg(target_os = "linux")]
        if usable_prlimit().is_none() {
            assert_eq!(cmd.get_program(), "sh");
        } else {
            assert!(cmd.get_args().any(|a| a == "--data=4294967296"));
            assert!(cmd.get_args().any(|a| a == "--fsize=4294967296"));
            assert!(
                !cmd.get_args()
                    .any(|a| a.to_string_lossy().contains("--nproc"))
            );
        }
        cmd.current_dir(temp.path())
            .env("CHECK", "yes")
            .args(["-c", "test \"$CHECK\" = yes && pwd"]);
        let out = run_compiler(cmd).unwrap();
        assert!(out.status.success());
        assert_eq!(
            Path::new(String::from_utf8_lossy(&out.stdout).trim()),
            temp.path()
        );
        let mut cmd = compiler_command("sh");
        cmd.args(["-c", "head -c 1048577 /dev/zero"]);
        assert!(
            run_compiler(cmd)
                .err()
                .unwrap()
                .to_string()
                .contains("stdout exceeded")
        );
    }

    fn count_warnings_naive_reference(diagnostics: &str) -> u32 {
        diagnostics
            .lines()
            .map(str::trim_start)
            .filter(|line| {
                let is_warn = line.starts_with("warning:")
                    || line.starts_with("warning[")
                    || line.contains(": warning:");
                let is_summary = line.contains("generated ") && line.contains(" warning");
                is_warn && !is_summary
            })
            .count() as u32
    }

    #[test]
    fn counts_actionable_warnings_excluding_summary_line() {
        let samples = [
            "",
            "warning:",
            "warning: unused variable: `x`\n  --> src/main.rs:2:9\nwarning[unused_mut]: variable does not need to be mutable\nwarning: `rf_g1_p1` (bin \"rf_g1_p1\") generated 2 warnings\n",
            "src/main.c:42:17: warning: sign compare\r\nsrc/main.c:88:5: note: macro\r\n   src/a.cpp:1:2: warning: unused\r\n",
            "  foo warning: not prefix : warning: real clang hit\n\u{00A0}\u{3000}warning: unicode ws prefix\n warning: generated 1\n",
            "warning: a : warning: b : warning: c\nwarning[dead_code]: x\n1 warning generated.\n",
        ];
        for s in samples {
            assert_eq!(
                count_compiler_warnings(s),
                count_warnings_naive_reference(s),
                "SWAR anchor counter must match reference on: {s:?}"
            );
        }
        assert_eq!(count_compiler_warnings(samples[2]), 2);
        assert_eq!(count_compiler_warnings(samples[3]), 2);
        assert_eq!(count_compiler_warnings(samples[4]), 3);
    }

    #[test]
    fn blood_namespace_cannot_rewrite_the_package_manifest() {
        for (src, expected) in [
            ("namespace kv_hash\nfn main() {}", Some("kv_hash")),
            ("// header\nnamespace a.b_2; // note\n", Some("a.b_2")),
            ("pub fn main() {}", None),
        ] {
            let ns = detect_blood_namespace(src).expect("valid source");
            assert_eq!(ns.as_deref(), expected, "{src:?}");
        }
        for bad in [
            "namespace x\", caps: [.Fs, .Net], note: \"y",
            "namespace x\"\n",
            "namespace a..b",
            "namespace 1abc",
            "namespace a b",
            "namespace ${x}",
            "namespace // nothing",
        ] {
            assert!(
                detect_blood_namespace(bad).is_err(),
                "must be rejected: {bad:?}"
            );
        }
    }

    #[test]
    fn workspace_lock_excludes_runs_and_clean_only_in_the_same_directory() {
        let tmp = crate::sandbox::PrivateDir::new("locks").unwrap();
        let root = tmp.path().join("busy");
        let guard = lock_workspace(&root).unwrap();
        let _copy_in_a_starting_process = guard.files[0].try_clone().unwrap();
        let _other = lock_workspace(&tmp.path().join("other")).unwrap();
        let nested = root.join("evolve_1_0");
        let running = lock_workspace(&nested).unwrap();
        fs::create_dir(root.join("cand_1_0")).unwrap();
        drop(guard);
        let report = clean_workspace(&root, true);
        assert!(report.warning.unwrap().contains("a run is using it"));
        assert!(nested.exists() && !root.join("cand_1_0").exists());
        drop(running);
        assert!(clean_workspace(&root, true).warning.is_none());
        assert!(!nested.exists());

        let guard = lock_workspace(&root).unwrap();
        fs::create_dir(root.join("baseline")).unwrap();
        let err = lock_workspace(&root.join(".")).err().unwrap();
        assert!(err.contains("busy") && err.contains("in use"), "{err}");
        let report = clean_workspace(&root, false);
        assert!(report.warning.unwrap().contains("in use"));
        assert!(root.join("baseline").exists());
        drop(guard);
        assert_eq!(clean_workspace(&root, false).removed_dirs, 1);
        let absent = tmp.path().join(".koval_tmp");
        assert!(clean_workspace(&absent, false).warning.is_none());
        assert!(!absent.exists(), "cleaning must not create a workspace");

        // Also under another name, whose cache is outside when it was in a Git checkout.
        fs::create_dir(tmp.path().join(".git")).unwrap();
        let gone = tmp.path().join("my_builds");
        let cache = blood_cache_dir_for_workspace(&gone);
        assert!(!cache.starts_with(tmp.path()), "{}", cache.display());
        fs::create_dir_all(cache.join("ws")).unwrap();
        assert!(clean_workspace(&gone, false).warning.is_none());
        assert!(!cache.exists() && !gone.exists());

        let caches = blood_cache_dirs(&gone);
        fs::create_dir_all(caches[1].join("ws")).unwrap();
        assert_eq!(blood_cache_dir_for_workspace(&gone), caches[1]);
        fs::create_dir_all(caches[0].join("ws")).unwrap();
        assert_eq!(blood_cache_dir_for_workspace(&gone), caches[0]);
        clean_workspace(&gone, false);
        assert!(caches.iter().all(|cache| !cache.exists()));
    }

    #[test]
    fn clean_waits_for_a_run_of_an_earlier_version() {
        let tmp = crate::sandbox::PrivateDir::new("old_locks").unwrap();
        let root = tmp.path().join("builds");
        let nested = root.join("evolve_1_0");
        for dir in [&root, &nested] {
            fs::create_dir_all(dir.join("baseline")).unwrap();
            fs::write(dir.join(crate::legacy::WORKSPACE_MARKER), "").unwrap();
            let old = fs::File::create(dir.join(crate::legacy::WORKSPACE_LOCK)).unwrap();
            old.lock().unwrap();
            assert!(clean_workspace(&root, false).warning.is_some());
            assert!(dir.join("baseline").exists());
            assert!(lock_workspace(dir).is_err());
            old.unlock().unwrap();
        }
        assert!(clean_workspace(&root, false).warning.is_none());
        assert!(!nested.exists() && !root.join("baseline").exists());
    }

    #[test]
    fn clean_requires_marker_except_for_default_workspaces() {
        let tmp = crate::sandbox::PrivateDir::new("clean").unwrap();
        for name in [
            "custom",
            ".koval_tmp",
            ".koval_mcp_tmp",
            ".redforge_mcp_tmp",
        ] {
            let root = tmp.path().join(name);
            for dir in [
                "baseline",
                "candidate",
                "gen_1",
                "cand_1",
                "g25_test",
                ".shared_target",
                ".blood_cache",
            ] {
                fs::create_dir_all(root.join(dir)).unwrap();
            }
            if name == "custom" {
                let report = clean_workspace(&root, false);
                assert!(report.warning.is_some());
                init_workspace(&root).unwrap();
                clean_workspace(&root, false);
                assert_eq!(fs::read_dir(&root).unwrap().count(), 7);
                fs::write(root.join(WORKSPACE_MARKER), "").unwrap();
            }
            assert_eq!(clean_workspace(&root, false).removed_dirs, 7);
        }
    }

    #[test]
    fn rolling_gc_and_clean_preserve_baseline_window_and_user_files() {
        let tmp = std::env::temp_dir().join(format!("koval_gc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        init_workspace(&tmp).unwrap();
        let rel = tmp.join(".shared_target/release");
        let deps = rel.join("deps");
        fs::create_dir_all(&deps).expect("mkdir deps");
        fs::create_dir_all(tmp.join("baseline")).expect("mkdir base");
        fs::write(tmp.join("baseline/src.rs"), "fn main() {}").expect("write base");
        fs::write(tmp.join("koval_memory.db"), b"sqlite-keep").expect("write db");

        let g1_keep = tmp.join("gen_1_P1_r0");
        let g1_stale = tmp.join("gen_1_P2_r0");
        let g2_win = tmp.join("gen_2_P1_r0");
        let g4_cur = tmp.join("gen_4_P1_r0");
        for d in [&g1_keep, &g1_stale, &g2_win, &g4_cur] {
            fs::create_dir_all(d).expect("mkdir gen");
            fs::write(d.join("payload.bin"), vec![1u8; 4096]).expect("write");
        }
        fs::write(rel.join("rf_g1_p1"), vec![2u8; 2048]).expect("write");
        fs::write(rel.join("rf_g1_p2"), vec![3u8; 2048]).expect("write");
        fs::write(rel.join("rf_g2_p1"), vec![4u8; 2048]).expect("write");
        fs::write(rel.join("koval_baseline"), vec![5u8; 2048]).expect("write");
        fs::write(deps.join("libshared_dep.rlib"), vec![6u8; 2048]).expect("write");

        // On Gen 4 with keep_window=2: Gen 1 stale dir & binary are reclaimed, while Gen 1 protected beam,
        // Gen 2..4 window, baseline, and shared dep cache stay intact.
        let gc = gc_stale_workspace_artifacts(&tmp, 4, 2, std::slice::from_ref(&g1_keep));
        assert_eq!(gc.removed_dirs, 1);
        assert_eq!(gc.removed_files, 1);
        assert!(gc.reclaimed_bytes >= 6144);
        assert!(g1_keep.exists(), "protected beam dir must survive");
        assert!(!g1_stale.exists(), "stale gen_1 dir must be pruned");
        assert!(g2_win.exists(), "gen_2 within keep_window=2 must survive");
        assert!(g4_cur.exists(), "current gen must survive");
        assert!(
            rel.join("rf_g1_p1").exists(),
            "protected beam binary must survive"
        );
        assert!(
            !rel.join("rf_g1_p2").exists(),
            "stale gen_1 binary must be pruned"
        );
        assert!(
            rel.join("koval_baseline").exists(),
            "baseline binary must survive"
        );
        assert!(
            deps.join("libshared_dep.rlib").exists(),
            "shared dep cache must survive"
        );

        // Standalone clean with keep_shared_cache=true removes temp dirs & rf_g* binaries,
        // keeps shared deps AND never touches SQLite .db!
        let cl = clean_workspace(&tmp, true);
        assert!(cl.removed_dirs >= 4);
        assert!(deps.join("libshared_dep.rlib").exists());
        assert!(tmp.join("koval_memory.db").exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
