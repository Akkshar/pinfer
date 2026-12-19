//! `~/pi-lock` (PLAN.md §7.3), the same format as `pi/pi-lock`: one line
//! `<project> <ISO time> <what>` created with O_EXCL, plus
//! `~/pi-lock.d/<project>` holding pid, boot_id and host. The lock is only
//! ever removed by its owner; another project's lock is never broken.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::PROJECT;

pub fn lock_path() -> PathBuf {
    if let Ok(p) = std::env::var("PI_LOCK") {
        return PathBuf::from(p);
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join("pi-lock")
}

fn info_path(lock: &std::path::Path) -> PathBuf {
    let mut d = lock.as_os_str().to_owned();
    d.push(".d");
    PathBuf::from(d).join(PROJECT)
}

/// The current holder's line, if the lock exists.
pub fn holder() -> Option<String> {
    fs::read_to_string(lock_path())
        .ok()
        .map(|s| s.trim().to_string())
}

/// Local time with offset, like `date -Is` (the Pi runs in UTC).
fn iso_now() -> String {
    let ms = crate::timefmt::now_unix_ms();
    let s = crate::timefmt::iso_utc_ms(ms);
    // "YYYY-MM-DDTHH:MM:SS.mmm+00:00" -> drop the milliseconds.
    format!("{}{}", &s[..19], &s[23..])
}

#[derive(Debug)]
pub struct LockGuard {
    path: PathBuf,
    line: String,
}

impl LockGuard {
    pub fn line(&self) -> &str {
        &self.line
    }
}

/// Try once. `Err(Some(holder))` when someone else holds it.
pub fn try_acquire(what: &str) -> Result<LockGuard, Option<String>> {
    let path = lock_path();
    let what: String = what
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    let line = format!("{PROJECT} {} {what}", iso_now());
    match OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(mut f) => {
            if writeln!(f, "{line}").is_err() {
                let _ = fs::remove_file(&path);
                return Err(None);
            }
            let info = info_path(&path);
            if let Some(dir) = info.parent() {
                let _ = fs::create_dir_all(dir);
            }
            let _ = fs::write(
                &info,
                format!(
                    "pid={}\nboot_id={}\nhost={}\n",
                    std::process::id(),
                    crate::procfs::boot_id(),
                    crate::procfs::hostname()
                ),
            );
            Ok(LockGuard { path, line })
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            Err(Some(holder().unwrap_or_default()))
        }
        Err(_) => Err(None),
    }
}

/// Poll every 30 s until free or `wait` runs out.
pub fn acquire_wait(what: &str, wait: Duration) -> io::Result<LockGuard> {
    let t0 = Instant::now();
    loop {
        match try_acquire(what) {
            Ok(g) => return Ok(g),
            Err(None) => return Err(io::Error::other("cannot create the lock file")),
            Err(Some(h)) => {
                if t0.elapsed() >= wait
                    || crate::measure::STOP.load(std::sync::atomic::Ordering::SeqCst)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        format!("pi-lock held: {h}"),
                    ));
                }
                eprintln!("pi-lock held by: {h}; waiting");
                std::thread::sleep(Duration::from_secs(30).min(wait.saturating_sub(t0.elapsed())));
            }
        }
    }
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        // Remove only if the file still holds our line.
        if fs::read_to_string(&self.path).is_ok_and(|s| s.trim() == self.line) {
            let _ = fs::remove_file(info_path(&self.path));
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_refuse_release() {
        let dir = std::env::temp_dir().join(format!("pinfer-lock-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("pi-lock");
        // SAFETY: no other test reads or writes PI_LOCK.
        unsafe { std::env::set_var("PI_LOCK", &p) };
        let g = try_acquire("test run").unwrap();
        assert!(g.line().starts_with("pi-infer "));
        assert!(g.line().ends_with(" test_run"));
        assert_eq!(try_acquire("again").unwrap_err().unwrap(), g.line());
        drop(g);
        assert!(!p.exists());
        // A foreign lock is never removed.
        fs::write(&p, "project-c 2026-12-19T10:00:00+00:00 other\n").unwrap();
        assert!(try_acquire("x").is_err());
        assert!(p.exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
