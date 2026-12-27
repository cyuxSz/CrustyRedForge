#![forbid(unsafe_code)]

//! One supervised way to run a subprocess: a watchdog deadline, output that is read up to a fixed
//! cap, and a kill as soon as either limit is crossed. The oracle, the profiler and the PGO
//! training run all go through [`run_supervised`], so no path can wait forever or let a candidate
//! fill the host's memory through a pipe.

use std::io::{Read, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

/// Largest stdout accepted when no tighter bound is known (e.g. for the baseline itself).
pub const DEFAULT_MAX_STDOUT_BYTES: usize = 256 * 1024 * 1024;
/// Largest stderr accepted: enough for a full sanitizer report.
pub const MAX_STDERR_BYTES: usize = 1024 * 1024;

pub(crate) enum StdinSource {
    Null,
    Bytes(Vec<u8>),
    Handle(Stdio),
}

pub(crate) struct Limits {
    pub timeout_ms: u64,
    pub max_stdout_bytes: usize,
    pub max_stderr_bytes: usize,
    /// Also end what the process leaves running when it ends well. Not possible on Windows.
    pub end_leftovers: bool,
}

impl Limits {
    pub(crate) fn with_timeout(timeout_ms: u64) -> Self {
        Self {
            timeout_ms,
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
            max_stderr_bytes: MAX_STDERR_BYTES,
            end_leftovers: false,
        }
    }
}

pub(crate) struct Captured {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: String,
    /// Wall time from just before `spawn` until the process was reaped.
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Running,
    Finished,
    TimedOut,
    /// The process ended, but something it started still holds this stream open.
    LeftOpen(&'static str),
    Overflow(&'static str, usize),
}

struct State {
    phase: Phase,
    /// The process was already collected, so its pid may belong to somebody else by now.
    reaped: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Moves from `Running` to `next`; the first cause to arrive is the one that is reported.
    fn finish_with(&self, next: Phase) {
        let mut state = self.lock();
        if state.phase == Phase::Running {
            state.phase = next;
            self.changed.notify_all();
        }
    }
}

/// Reads at most `cap` bytes on its own thread. One byte more means the process broke its limit:
/// the watchdog is told to kill it and the pipe is dropped, so the process cannot block on it.
fn spawn_capped_reader(
    pipe: impl Read + Send + 'static,
    cap: usize,
    name: &'static str,
    shared: &Arc<Shared>,
) -> Receiver<Vec<u8>> {
    let (tx, rx) = channel();
    let shared = Arc::clone(shared);
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = pipe
            .take((cap as u64).saturating_add(1))
            .read_to_end(&mut buf);
        if buf.len() > cap {
            buf.truncate(cap);
            shared.finish_with(Phase::Overflow(name, cap));
        }
        let _ = tx.send(buf);
    });
    rx
}

static ACTIVE: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Called from the CLI's Ctrl+C handler thread. Unix jobs have left the terminal group.
pub fn interrupt_jobs() {
    for &pid in ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        kill_job(pid);
    }
}

fn kill_job(pid: u32) {
    #[cfg(unix)]
    {
        let kill = if std::path::Path::new("/bin/kill").is_file() {
            "/bin/kill"
        } else {
            "kill"
        };
        let _ = Command::new(kill)
            .args(["-9", "--", &format!("-{pid}")])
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

/// Runs `cmd` to completion under `limits`. Returns `Err` on spawn failure, timeout or when an
/// output stream exceeds its cap; a non-zero exit is reported through `status`.
pub(crate) fn run_supervised(
    mut cmd: Command,
    stdin: StdinSource,
    capture_stdout: bool,
    limits: &Limits,
) -> Result<Captured, String> {
    let mut stdin_data = None;
    match stdin {
        StdinSource::Null => cmd.stdin(Stdio::null()),
        StdinSource::Handle(handle) => cmd.stdin(handle),
        StdinSource::Bytes(data) => {
            stdin_data = Some(data);
            cmd.stdin(Stdio::piped())
        }
    };
    cmd.stdout(if capture_stdout {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stderr(Stdio::piped());

    let budget = Duration::from_millis(limits.timeout_ms.max(250));
    let t0 = Instant::now();
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "failed to spawn {}: {e}",
            cmd.get_program().to_string_lossy()
        )
    })?;
    let pid = child.id();
    active.push(pid);
    drop(active);
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            phase: Phase::Running,
            reaped: false,
        }),
        changed: Condvar::new(),
    });

    if let (Some(mut pipe), Some(data)) = (child.stdin.take(), stdin_data) {
        // Ends by itself: once the process is gone the write fails with a broken pipe.
        thread::spawn(move || {
            let _ = pipe.write_all(&data);
        });
    }
    let stdout_rx = child
        .stdout
        .take()
        .map(|p| spawn_capped_reader(p, limits.max_stdout_bytes, "stdout", &shared));
    let stderr_rx = child
        .stderr
        .take()
        .map(|p| spawn_capped_reader(p, limits.max_stderr_bytes, "stderr", &shared));

    let watchdog_shared = Arc::clone(&shared);
    let end_leftovers = limits.end_leftovers;
    let watchdog = thread::spawn(move || {
        let guard = watchdog_shared.lock();
        let (mut state, _) = watchdog_shared
            .changed
            .wait_timeout_while(guard, budget, |s| s.phase == Phase::Running)
            .unwrap_or_else(|e| e.into_inner());
        // Once the process has ended, the caller is only draining its output, against a deadline of
        // its own: calling that a timeout would hide what is holding the pipe.
        if state.phase == Phase::Running {
            if state.reaped {
                state = watchdog_shared
                    .changed
                    .wait_while(state, |s| s.phase == Phase::Running)
                    .unwrap_or_else(|e| e.into_inner());
            } else {
                state.phase = Phase::TimedOut;
            }
        }
        // A group can outlive its leader. Never signal a recycled individual PID.
        let ended_well = state.phase == Phase::Finished && !end_leftovers;
        if !ended_well && (!state.reaped || cfg!(unix)) {
            kill_job(pid);
        }
    });

    let waited = child.wait();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    shared.lock().reaped = true;
    #[cfg(windows)]
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&id| id != pid);

    // Collect the output before declaring success: bytes still in the pipe count against the cap.
    // The wait is bounded too, because a grandchild may outlive the process and hold the pipe open.
    let collect = |rx: Option<Receiver<Vec<u8>>>, name: &'static str| -> Vec<u8> {
        let Some(rx) = rx else {
            return Vec::new();
        };
        let left = Duration::from_millis(500);
        rx.recv_timeout(left).unwrap_or_else(|_| {
            shared.finish_with(Phase::LeftOpen(name));
            Vec::new()
        })
    };
    let stdout = collect(stdout_rx, "stdout");
    let stderr = collect(stderr_rx, "stderr");
    shared.finish_with(Phase::Finished);
    let _ = watchdog.join();
    #[cfg(not(windows))]
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&id| id != pid);

    let status = waited.map_err(|e| format!("wait error: {e}"))?;
    let phase = shared.lock().phase;
    match phase {
        Phase::TimedOut => Err(format!(
            "timeout exceeded ({} ms) — killed",
            limits.timeout_ms
        )),
        Phase::LeftOpen(name) => Err(format!(
            "ended after {elapsed_ms:.0} ms but left a process behind holding {name} open"
        )),
        Phase::Overflow(name, cap) => Err(format!("{name} exceeded its {cap}-byte limit — killed")),
        Phase::Running | Phase::Finished => Ok(Captured {
            status,
            stdout,
            stderr: String::from_utf8_lossy(&stderr).into_owned(),
            elapsed_ms,
        }),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str) -> Command {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        cmd
    }

    fn limits(timeout_ms: u64, max_stdout_bytes: usize) -> Limits {
        Limits {
            max_stdout_bytes,
            ..Limits::with_timeout(timeout_ms)
        }
    }

    #[test]
    fn output_at_the_cap_passes_and_one_more_byte_is_rejected() {
        let ok = run_supervised(
            sh("printf 12345678"),
            StdinSource::Null,
            true,
            &limits(5_000, 8),
        )
        .expect("8 bytes fit in 8");
        assert_eq!(ok.stdout, b"12345678");

        let err = run_supervised(
            sh("printf 123456789"),
            StdinSource::Null,
            true,
            &limits(5_000, 8),
        )
        .err()
        .expect("9 bytes must not fit in 8");
        assert!(err.contains("stdout exceeded its 8-byte limit"), "{err}");
    }

    #[test]
    fn endless_output_is_killed_long_before_the_deadline() {
        for (script, stream) in [
            ("while :; do echo flood; done", "stdout"),
            ("while :; do echo flood >&2; done", "stderr"),
        ] {
            let t0 = Instant::now();
            let err = run_supervised(sh(script), StdinSource::Null, true, &limits(60_000, 4096))
                .err()
                .expect("endless output must be rejected");
            assert!(err.contains(&format!("{stream} exceeded")), "{err}");
            assert!(t0.elapsed() < Duration::from_secs(30));
        }
    }

    #[test]
    fn a_grandchild_holding_the_pipe_cannot_hang_the_caller() {
        // With the shortest budget, the watchdog's deadline always passes while the output is read.
        for timeout_ms in [250, 500] {
            let t0 = Instant::now();
            let limits = limits(timeout_ms, 64);
            let err = run_supervised(sh("sleep 20 &"), StdinSource::Null, true, &limits)
                .err()
                .expect("the pipe never closes in time");
            assert!(err.contains("left a process behind"), "{err}");
            assert!(t0.elapsed() < Duration::from_secs(10));
        }
    }

    #[test]
    fn descendants_cannot_keep_running_after_exit_or_timeout() {
        let dir = crate::sandbox::PrivateDir::new("supervisor").unwrap();
        for tail in ["", "wait"] {
            let mut cmd = sh(&format!("(sleep 1; echo leaked > marker) & {tail}"));
            cmd.current_dir(dir.path());
            assert!(run_supervised(cmd, StdinSource::Null, true, &limits(300, 64)).is_err());
        }
        thread::sleep(Duration::from_millis(1100));
        assert!(!dir.path().join("marker").exists());
    }

    #[test]
    fn a_process_that_outlives_its_deadline_is_reported_as_a_timeout() {
        let err = run_supervised(
            sh("exec sleep 20"),
            StdinSource::Null,
            true,
            &limits(300, 64),
        )
        .err()
        .expect("it must be killed");
        assert!(err.contains("timeout exceeded (300 ms)"), "{err}");
    }
}
