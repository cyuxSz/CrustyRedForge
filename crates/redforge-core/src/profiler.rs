#![forbid(unsafe_code)]

use crate::contract::Language;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

static PROFILER_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
        let mut parts = vec![format!("peak_rss={}KB", self.peak_rss_kb)];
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
        if let Some(bp) = &self.blood_profile_summary {
            parts.push(format!("blood_profile=[{bp}]"));
        }
        if !self.blood_budget_warnings.is_empty() {
            parts.push(format!(
                "budget_warnings=[{}]",
                self.blood_budget_warnings.join(" ; ")
            ));
        }
        parts.join(", ")
    }
}

/// Parses optional `REDFORGE_METRIC:key=val` markers emitted on stderr by GPU/instrumented kernels.
pub fn parse_stderr_gpu_markers(stderr: &str) -> (Option<f64>, Option<u64>) {
    let mut gpu_ms = None;
    let mut vram_kb = None;
    for line in stderr.lines() {
        if let Some(rest) = line.trim().strip_prefix("REDFORGE_METRIC:") {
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
        let seq = PROFILER_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "redforge_prof_in_{}_{}.bin",
            std::process::id(),
            seq
        ));
        fs::write(&path, data).ok()?;
        Some(Self { path })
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

struct CapturedSubprocess {
    success: bool,
    stdout: String,
    stderr: String,
}

/// Safe (`#![forbid(unsafe_code)]`) cross-platform process termination by PID used by timeout watchdogs.
pub(crate) fn kill_process_by_pid(pid: u32) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Runs a profiler subprocess with redirected file stdin (eliminating stdin/stdout pipe deadlocks
/// even for >1 MB payloads), concurrent output readers, and a strict watchdog timeout.
fn run_with_timeout(
    mut cmd: Command,
    stdin_file: Option<&TempInputFile>,
    capture_stdout: bool,
    timeout_ms: u64,
) -> Option<CapturedSubprocess> {
    if let Some(tf) = stdin_file {
        cmd.stdin(tf.open_stdio()?);
    } else {
        cmd.stdin(Stdio::null());
    }
    if capture_stdout {
        cmd.stdout(Stdio::piped());
    } else {
        cmd.stdout(Stdio::null());
    }
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().ok()?;

    let stdout_handle = child.stdout.take().map(|mut r| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).to_string()
        })
    });
    let stderr_handle = child.stderr.take().map(|mut r| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).to_string()
        })
    });

    let pid = child.id();
    let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
    let timed_out = Arc::new(AtomicBool::new(false));

    let watchdog_done = Arc::clone(&done_pair);
    let watchdog_timed_out = Arc::clone(&timed_out);
    let deadline = Duration::from_millis(timeout_ms.max(250));

    let watchdog = thread::spawn(move || {
        let (lock, cvar) = &*watchdog_done;
        let Ok(guard) = lock.lock() else {
            return;
        };
        let (finished, _) = cvar
            .wait_timeout_while(guard, deadline, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        if !*finished {
            watchdog_timed_out.store(true, Ordering::SeqCst);
            kill_process_by_pid(pid);
        }
    });

    let status = child.wait().ok()?;

    {
        let (lock, cvar) = &*done_pair;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_all();
        }
    }
    let _ = watchdog.join();

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if timed_out.load(Ordering::SeqCst) {
        return None;
    }

    Some(CapturedSubprocess {
        success: status.success(),
        stdout,
        stderr,
    })
}

/// Collects Peak RSS + page faults (GNU `/usr/bin/time -v` on Linux, PowerShell `.PeakWorkingSet64` on Windows),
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

    if Path::new("/usr/bin/time").exists() {
        collect_linux_gnu_time(&mut prof, binary, tmp_in, timeout_ms);
    } else if cfg!(windows)
        && let Some(rss_kb) = measure_windows_peak_rss_kb(binary, tmp_in, timeout_ms)
    {
        prof.peak_rss_kb = rss_kb;
    }

    collect_linux_perf(&mut prof, binary, tmp_in, timeout_ms);

    if language == Language::Blood
        && let Some(wd) = work_dir
    {
        prof.blood_profile_summary = collect_blood_profile_summary(wd, binary, tmp_in, timeout_ms);
    }

    prof
}

fn collect_linux_gnu_time(
    prof: &mut HardwareProfile,
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) {
    let mut cmd = Command::new("/usr/bin/time");
    cmd.arg("-v").arg(binary);
    crate::oracle::apply_isolated_candidate_env(&mut cmd, false);
    if let Some(out) = run_with_timeout(cmd, Some(tmp_in), false, timeout_ms) {
        for line in out.stderr.lines() {
            if line.contains("Maximum resident set size") {
                prof.peak_rss_kb = parse_colon_u64(line).unwrap_or(0);
            } else if line.contains("Minor (reclaiming a frame) page faults") {
                prof.minor_page_faults = parse_colon_u64(line);
            } else if line.contains("Major (requiring I/O) page faults") {
                prof.major_page_faults = parse_colon_u64(line);
            }
        }
    }
}

fn collect_linux_perf(
    prof: &mut HardwareProfile,
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) {
    let perf_bin = std::env::var_os("PATH")
        .and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|d| d.join("perf"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| PathBuf::from("perf"));
    let mut cmd = Command::new(perf_bin);
    cmd.args([
        "stat",
        "-x,",
        "-e",
        "instructions,cycles,cache-misses,branch-misses",
        "--",
    ])
    .arg(binary);
    crate::oracle::apply_isolated_candidate_env(&mut cmd, false);

    if let Some(out) = run_with_timeout(cmd, Some(tmp_in), false, timeout_ms)
        && out.success
    {
        for line in out.stderr.lines() {
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() >= 3 {
                let val = cols[0].trim().parse::<u64>().ok();
                if cols[2].contains("instructions") {
                    prof.instructions = val;
                } else if cols[2].contains("cycles") {
                    prof.cycles = val;
                } else if cols[2].contains("cache-misses") {
                    prof.cache_misses = val;
                } else if cols[2].contains("branch-misses") {
                    prof.branch_misses = val;
                }
            }
        }
    }
}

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

/// Runs `blood profile <ENTRY>` in the candidate package dir (falling back to `--bin`)
/// with scoped `BLOOD_CACHE_DIR` and stripped secrets, extracting static traps, runtime allocs,
/// and live heap stats. Surfaces explicit diagnostics on error instead of silently hiding failures.
fn collect_blood_profile_summary(
    work_dir: &Path,
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) -> Option<String> {
    let blood_cache_dir = crate::compiler::resolve_blood_cache_dir(work_dir);
    let mut cmd = Command::new("blood");
    cmd.current_dir(work_dir)
        .env("NO_COLOR", "1")
        .env("BLOOD_CACHE_MAX_GB", "2");
    if let Ok(cache_dir) = blood_cache_dir {
        cmd.env("BLOOD_CACHE_DIR", cache_dir);
    }
    crate::compiler::strip_secret_env_vars(&mut cmd);

    cmd.arg("--no-color").arg("profile");
    if let Some(entry) = read_blood_package_entry(work_dir) {
        cmd.arg(entry).arg("--release");
    } else {
        cmd.arg("--bin").arg(binary);
    }
    cmd.args([
        "--alloc",
        "--heap-live",
        "--no-checksum",
        "--runs",
        "1",
        "--warmup",
        "0",
    ]);

    let out = match run_with_timeout(cmd, Some(tmp_in), true, timeout_ms) {
        Some(o) => o,
        None => return Some("blood profile error: timed out or failed to spawn".into()),
    };

    let combined = format!("{}\n{}", out.stdout, out.stderr);
    if !out.success {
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

/// Safe Windows fallback (`#![forbid(unsafe_code)]`): feeds wire input asynchronously from a temp file
/// while concurrently draining stdout to avoid pipe deadlocks, enforcing `timeout_ms`.
fn measure_windows_peak_rss_kb(
    binary: &Path,
    tmp_in: &TempInputFile,
    timeout_ms: u64,
) -> Option<u64> {
    let bin_escaped = binary.to_string_lossy().replace('\'', "''");
    let in_escaped = tmp_in.path.to_string_lossy().replace('\'', "''");
    let timeout_ms_clamped = timeout_ms.max(250);

    let ps_script = format!(
        "$psi = New-Object System.Diagnostics.ProcessStartInfo;\
         $psi.FileName = '{bin_escaped}';\
         $psi.RedirectStandardInput = $true;\
         $psi.RedirectStandardOutput = $true;\
         $psi.UseShellExecute = $false;\
         $p = [System.Diagnostics.Process]::Start($psi);\
         $drainTask = $p.StandardOutput.BaseStream.CopyToAsync([System.IO.Stream]::Null);\
         $inStream = [System.IO.File]::OpenRead('{in_escaped}');\
         $writeTask = $inStream.CopyToAsync($p.StandardInput.BaseStream).ContinueWith([Action[System.Threading.Tasks.Task]]{{ param($t) $inStream.Dispose(); try {{ $p.StandardInput.Close() }} catch {{}} }});\
         $sw = [System.Diagnostics.Stopwatch]::StartNew();\
         $peak = 0;\
         while (-not $p.HasExited) {{\
           try {{ $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) {{ $peak = $p.PeakWorkingSet64 }} }} catch {{}};\
           if ($sw.ElapsedMilliseconds -gt {timeout_ms_clamped}) {{ try {{ $p.Kill() }} catch {{}}; exit 124 }};\
           Start-Sleep -Milliseconds 1\
         }};\
         try {{ $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) {{ $peak = $p.PeakWorkingSet64 }} }} catch {{}};\
         $p.WaitForExit();\
         try {{ $drainTask.Wait(1000) | Out-Null; $writeTask.Wait(1000) | Out-Null }} catch {{}};\
         Write-Output ([math]::Floor($peak / 1024))"
    );

    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &ps_script]);
    let out = run_with_timeout(cmd, None, true, timeout_ms_clamped.saturating_add(2000))?;
    if !out.success {
        return None;
    }
    out.stdout
        .lines()
        .rev()
        .find_map(|l| l.trim().parse::<u64>().ok())
}

fn parse_colon_u64(line: &str) -> Option<u64> {
    line.split(':').nth(1)?.trim().parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gpu_stderr_markers() {
        let stderr = "info: init\nREDFORGE_METRIC:gpu_ms=1.75\nREDFORGE_METRIC:vram_kb=8192\n";
        let (gms, vram) = parse_stderr_gpu_markers(stderr);
        assert_eq!(gms, Some(1.75));
        assert_eq!(vram, Some(8192));
    }
}
