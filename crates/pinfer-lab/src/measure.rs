//! `pinfer-measure`: run a command and record wall time, peak RSS, the
//! anon/file RSS split and PMU counts (PLAN.md §4.1). Works the same for
//! both engines, because it only wraps the process.
//!
//! The child is started with a plain fork/exec so the counters can be
//! attached to its pid *before* it execs (`enable_on_exec`, `inherit`):
//! std's `Command` with `pre_exec` would block the parent inside `spawn()`
//! while the child waits, so it cannot do this.
//!
//! RSS comes from `/proc/<pid>/statm` every `rss_interval` (O(1) in the
//! kernel; smaps_rollup walks the page tables and would steal CPU from the
//! run), and the peak from `wait4`'s `ru_maxrss`.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::cpus::CpuMask;
use crate::perf::{Counter, EventSpec, Target};

/// Set by SIGINT/SIGTERM/SIGHUP once [`install_stop_handler`] ran.
pub static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

/// Route SIGINT, SIGTERM (and SIGHUP unless it is ignored, as under nohup)
/// to [`STOP`], so the caller can kill the child and clean up.
pub fn install_stop_handler() {
    for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: on_signal only stores to an atomic, which is
        // async-signal-safe. Reading the old disposition first keeps an
        // inherited SIG_IGN (nohup) in place.
        unsafe {
            let old = libc::signal(sig, on_signal as *const () as libc::sighandler_t);
            if old == libc::SIG_IGN {
                libc::signal(sig, libc::SIG_IGN);
            }
        }
    }
}

pub struct Options {
    pub argv: Vec<String>,
    /// The complete environment for the child.
    pub env: Vec<(String, String)>,
    /// Process affinity set before exec.
    pub cpus: Option<Vec<usize>>,
    /// Redirect the child's stdout / stderr to these files (else inherit).
    pub stdout: Option<PathBuf>,
    pub stderr: Option<PathBuf>,
    pub events: Vec<EventSpec>,
    pub rss_interval: Duration,
    pub timeout: Option<Duration>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Rss {
    pub samples: u32,
    pub peak_resident_kb: u64,
    pub peak_anon_kb: u64,
    /// File-backed + shmem resident (statm "shared").
    pub peak_file_kb: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Pmu {
    pub value: Option<u64>,
    pub enabled_ns: Option<u64>,
    pub running_ns: Option<u64>,
    pub multiplexed: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Outcome {
    pub argv: Vec<String>,
    pub cpus: Option<Vec<usize>>,
    pub pid: i32,
    pub start_unix_ms: i64,
    pub end_unix_ms: i64,
    pub wall_s: f64,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub timed_out: bool,
    pub stopped: bool,
    pub maxrss_kb: i64,
    pub utime_s: f64,
    pub stime_s: f64,
    pub rss: Rss,
    pub pmu: BTreeMap<String, Pmu>,
}

impl Outcome {
    pub fn ok(&self) -> bool {
        self.exit_code == Some(0) && !self.timed_out && !self.stopped
    }
}

fn resolve(prog: &str, env: &[(String, String)]) -> io::Result<PathBuf> {
    if prog.contains('/') {
        return Ok(PathBuf::from(prog));
    }
    let path = env
        .iter()
        .find(|(k, _)| k == "PATH")
        .map_or("/usr/bin:/bin", |(_, v)| v.as_str());
    path.split(':')
        .map(|d| Path::new(d).join(prog))
        .find(|p| p.is_file())
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{prog}: not on PATH")))
}

fn cstr(s: &[u8]) -> io::Result<CString> {
    CString::new(s).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in argument"))
}

fn pipe_cloexec() -> io::Result<[libc::c_int; 2]> {
    let mut fds = [0; 2];
    // SAFETY: fds is a valid 2-element array for pipe2 to fill.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(fds)
}

fn close(fd: libc::c_int) {
    // SAFETY: closing an fd this function owns; errors are irrelevant here.
    unsafe {
        libc::close(fd);
    }
}

fn tv_secs(tv: libc::timeval) -> f64 {
    tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6
}

/// Run the command to completion under the counters.
pub fn run(opts: &Options) -> io::Result<Outcome> {
    if opts.argv.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty command"));
    }
    // Everything the child touches is prepared before fork: after fork in a
    // threaded process the child may only make async-signal-safe calls.
    let path = cstr(resolve(&opts.argv[0], &opts.env)?.as_os_str().as_bytes())?;
    let argv_c: Vec<CString> = opts
        .argv
        .iter()
        .map(|a| cstr(a.as_bytes()))
        .collect::<io::Result<_>>()?;
    let env_c: Vec<CString> = opts
        .env
        .iter()
        .map(|(k, v)| cstr(format!("{k}={v}").as_bytes()))
        .collect::<io::Result<_>>()?;
    let mut argv_p: Vec<*const libc::c_char> = argv_c.iter().map(|c| c.as_ptr()).collect();
    argv_p.push(std::ptr::null());
    let mut env_p: Vec<*const libc::c_char> = env_c.iter().map(|c| c.as_ptr()).collect();
    env_p.push(std::ptr::null());
    let mask = opts.cpus.as_deref().map(CpuMask::from_cpus);
    let out_f = opts.stdout.as_deref().map(File::create).transpose()?;
    let err_f = opts.stderr.as_deref().map(File::create).transpose()?;
    let out_fd = out_f.as_ref().map_or(-1, |f| f.as_raw_fd());
    let err_fd = err_f.as_ref().map_or(-1, |f| f.as_raw_fd());
    let go = pipe_cloexec()?;
    let errp = pipe_cloexec()?;

    // SAFETY: fork has no preconditions; the child branch below only calls
    // async-signal-safe functions on data prepared above and never returns.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(io::Error::last_os_error());
    }
    if pid == 0 {
        // SAFETY: child after fork: raw syscalls only, then execve or _exit.
        unsafe {
            libc::setpgid(0, 0);
            if let Some(m) = &mask {
                libc::sched_setaffinity(
                    0,
                    std::mem::size_of::<CpuMask>(),
                    (m as *const CpuMask).cast(),
                );
            }
            libc::close(go[1]);
            let mut b = 0u8;
            let n = libc::read(go[0], (&raw mut b).cast(), 1);
            if n != 1 || b != 1 {
                libc::_exit(126);
            }
            if out_fd >= 0 {
                libc::dup2(out_fd, 1);
            }
            if err_fd >= 0 {
                libc::dup2(err_fd, 2);
            }
            libc::execve(path.as_ptr(), argv_p.as_ptr(), env_p.as_ptr());
            let e: i32 = *libc::__errno_location();
            libc::write(errp[1], (&raw const e).cast(), 4);
            libc::_exit(127);
        }
    }

    close(go[0]);
    close(errp[1]);
    let counters: Vec<(String, io::Result<Counter>)> = opts
        .events
        .iter()
        .map(|e| (e.name.clone(), Counter::open(e, Target::ChildAtExec(pid))))
        .collect();
    let start_unix_ms = crate::timefmt::now_unix_ms();
    let t0 = Instant::now();
    let one = 1u8;
    // SAFETY: writing one byte from a valid buffer to our own pipe end.
    unsafe {
        libc::write(go[1], (&raw const one).cast(), 1);
    }
    close(go[1]);
    let mut e = [0u8; 4];
    // SAFETY: reading up to 4 bytes into a valid buffer. 0 bytes = exec ok
    // (the CLOEXEC write end closed), 4 bytes = errno from a failed exec.
    let n = unsafe { libc::read(errp[0], e.as_mut_ptr().cast(), 4) };
    close(errp[0]);
    drop((out_f, err_f));

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut status = 0;
        // SAFETY: rusage is plain data; zeroed is valid for wait4 to fill.
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: waiting on our own child with valid out-pointers.
        let r = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
        let _ = tx.send((r, status, ru, Instant::now()));
    });

    let page_kb = crate::procfs::page_size() / 1024;
    let mut rss = Rss::default();
    let mut timed_out = false;
    let mut stopped = false;
    let (r, status, ru, t_end) = loop {
        match rx.recv_timeout(opts.rss_interval) {
            Ok(x) => break x,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some((res, shared)) = crate::procfs::statm(pid) {
                    rss.samples += 1;
                    rss.peak_resident_kb = rss.peak_resident_kb.max(res * page_kb);
                    rss.peak_file_kb = rss.peak_file_kb.max(shared * page_kb);
                    rss.peak_anon_kb = rss.peak_anon_kb.max(res.saturating_sub(shared) * page_kb);
                }
                let over = opts.timeout.is_some_and(|t| t0.elapsed() > t);
                if (over && !timed_out) || (STOP.load(Ordering::SeqCst) && !stopped) {
                    timed_out |= over;
                    stopped |= !over;
                    // SAFETY: signalling our own child's process group.
                    unsafe {
                        libc::kill(-pid, libc::SIGKILL);
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(io::Error::other("wait4 thread died"));
            }
        }
    };
    let wall_s = (t_end - t0).as_secs_f64();
    if n == 4 {
        let errno = i32::from_ne_bytes(e);
        return Err(io::Error::from_raw_os_error(errno));
    }
    if r < 0 {
        return Err(io::Error::other("wait4 failed"));
    }

    let mut pmu = BTreeMap::new();
    for (name, c) in &counters {
        let entry = match c {
            Ok(c) => match c.read() {
                Ok(r) => Pmu {
                    value: Some(r.value),
                    enabled_ns: Some(r.enabled_ns),
                    running_ns: Some(r.running_ns),
                    multiplexed: r.multiplexed(),
                    error: None,
                },
                Err(e) => Pmu {
                    error: Some(format!("read: {e}")),
                    ..Pmu::default()
                },
            },
            Err(e) => Pmu {
                error: Some(format!("open: {e}")),
                ..Pmu::default()
            },
        };
        pmu.insert(name.clone(), entry);
    }

    let (exit_code, signal) = if libc::WIFEXITED(status) {
        (Some(libc::WEXITSTATUS(status)), None)
    } else if libc::WIFSIGNALED(status) {
        (None, Some(libc::WTERMSIG(status)))
    } else {
        (None, None)
    };
    Ok(Outcome {
        argv: opts.argv.clone(),
        cpus: opts.cpus.clone(),
        pid,
        start_unix_ms,
        end_unix_ms: crate::timefmt::now_unix_ms(),
        wall_s,
        exit_code,
        signal,
        timed_out,
        stopped,
        maxrss_kb: ru.ru_maxrss,
        utime_s: tv_secs(ru.ru_utime),
        stime_s: tv_secs(ru.ru_stime),
        rss,
        pmu,
    })
}

/// The current environment plus overrides (overrides win).
pub fn env_with(overrides: &BTreeMap<String, String>) -> Vec<(String, String)> {
    let mut env: BTreeMap<String, String> = std::env::vars().collect();
    for (k, v) in overrides {
        env.insert(k.clone(), v.clone());
    }
    env.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_true_and_false() {
        let mk = |argv: &[&str]| Options {
            argv: argv.iter().map(|s| s.to_string()).collect(),
            env: env_with(&BTreeMap::new()),
            cpus: None,
            stdout: None,
            stderr: None,
            events: vec![],
            rss_interval: Duration::from_millis(10),
            timeout: Some(Duration::from_secs(20)),
        };
        let o = run(&mk(&["true"])).unwrap();
        assert_eq!(o.exit_code, Some(0));
        assert!(o.ok());
        let o = run(&mk(&["false"])).unwrap();
        assert_eq!(o.exit_code, Some(1));
        assert!(run(&mk(&["/nonexistent/prog"])).is_err());
        let o = run(&mk(&["sh", "-c", "kill -9 $$"])).unwrap();
        assert_eq!(o.signal, Some(9));
    }
}
