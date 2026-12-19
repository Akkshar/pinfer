//! Small `/proc` readers: CPU busy time, per-process CPU, statm, meminfo.

use std::collections::HashMap;
use std::fs;
use std::time::Duration;

/// Read a sysfs/procfs file, trimmed; None if missing.
pub fn read_trim(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// `uname -r`.
pub fn kernel_release() -> String {
    read_trim("/proc/sys/kernel/osrelease").unwrap_or_default()
}

/// `uname -v` (the build banner, not the build host).
pub fn kernel_version() -> String {
    read_trim("/proc/sys/kernel/version").unwrap_or_default()
}

pub fn boot_id() -> String {
    read_trim("/proc/sys/kernel/random/boot_id").unwrap_or_default()
}

pub fn loadavg() -> String {
    read_trim("/proc/loadavg").unwrap_or_default()
}

pub fn hostname() -> String {
    read_trim("/proc/sys/kernel/hostname").unwrap_or_default()
}

pub fn page_size() -> u64 {
    // SAFETY: sysconf has no preconditions.
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if p > 0 { p as u64 } else { 4096 }
}

fn clk_tck() -> f64 {
    // SAFETY: sysconf has no preconditions.
    let t = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if t > 0 { t as f64 } else { 100.0 }
}

/// A `/proc/meminfo` field in kB.
pub fn meminfo_kb(field: &str) -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    text.lines()
        .find_map(|l| l.strip_prefix(field)?.strip_prefix(':'))
        .and_then(|v| v.split_whitespace().next()?.parse().ok())
}

/// (total, idle) jiffies of the aggregate `cpu` line of `/proc/stat`.
fn cpu_jiffies() -> Option<(u64, u64)> {
    let text = fs::read_to_string("/proc/stat").ok()?;
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let v: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|x| x.parse().ok())
        .collect();
    if v.len() < 5 {
        return None;
    }
    // user nice system idle iowait irq softirq steal (guest is inside user).
    let total: u64 = v.iter().take(8).sum();
    Some((total, v[3] + v[4]))
}

/// utime + stime (ticks) and comm of every process.
fn proc_ticks() -> HashMap<i32, (String, u64)> {
    let mut out = HashMap::new();
    let Ok(dir) = fs::read_dir("/proc") else {
        return out;
    };
    for ent in dir.flatten() {
        let Ok(pid) = ent.file_name().to_string_lossy().parse::<i32>() else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            continue;
        };
        if let Some(t) = parse_stat_ticks(&stat) {
            out.insert(pid, t);
        }
    }
    out
}

/// (comm, utime + stime) from a `/proc/<pid>/stat` line.
pub fn parse_stat_ticks(stat: &str) -> Option<(String, u64)> {
    let open = stat.find('(')?;
    let close = stat.rfind(')')?;
    let comm = stat[open + 1..close].to_string();
    // Fields after ") ": state(3) ... utime(14) stime(15), so 11 and 12 here.
    let rest: Vec<&str> = stat[close + 1..].split_whitespace().collect();
    let utime: u64 = rest.get(11)?.parse().ok()?;
    let stime: u64 = rest.get(12)?.parse().ok()?;
    Some((comm, utime + stime))
}

/// Gate 6 evidence over one window.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct BusyReport {
    /// CPUs' worth of non-idle time over the window.
    pub busy_cpus: f64,
    /// Processes above `min_pct` of one CPU: (pid, comm, %).
    pub procs: Vec<(i32, String, f64)>,
    pub loadavg: String,
}

/// Measure system busy time and per-process CPU over `window`, ignoring the
/// processes in `exclude` (the runner itself).
pub fn busy_check(window: Duration, exclude: &[i32], min_pct: f64) -> BusyReport {
    let a = cpu_jiffies();
    let pa = proc_ticks();
    std::thread::sleep(window);
    let b = cpu_jiffies();
    let pb = proc_ticks();
    let busy_cpus = match (a, b) {
        (Some((t0, i0)), Some((t1, i1))) if t1 > t0 => {
            let ncpu = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
            ((t1 - t0) - (i1 - i0).min(t1 - t0)) as f64 / (t1 - t0) as f64 * ncpu
        }
        _ => f64::NAN,
    };
    let secs = window.as_secs_f64().max(1e-3);
    let tck = clk_tck();
    let mut procs: Vec<(i32, String, f64)> = pb
        .iter()
        .filter(|(pid, _)| !exclude.contains(pid))
        .filter_map(|(pid, (comm, t1))| {
            let t0 = pa.get(pid).map_or(0, |x| x.1);
            let pct = t1.saturating_sub(t0) as f64 / tck / secs * 100.0;
            (pct > min_pct).then(|| (*pid, comm.clone(), pct))
        })
        .collect();
    procs.sort_by(|x, y| y.2.total_cmp(&x.2));
    BusyReport {
        busy_cpus,
        procs,
        loadavg: loadavg(),
    }
}

/// (resident, shared) pages from `/proc/<pid>/statm`. O(1) in the kernel,
/// unlike smaps_rollup, which walks the page tables.
pub fn statm(pid: i32) -> Option<(u64, u64)> {
    let s = fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
    let v: Vec<u64> = s
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    Some((*v.get(1)?, *v.get(2)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_line_with_spaces_in_comm() {
        let s =
            "1234 (my (odd) proc) S 1 1234 1234 0 -1 4194560 100 0 0 0 250 30 0 0 20 0 1 0 5 0 0";
        assert_eq!(
            parse_stat_ticks(s),
            Some(("my (odd) proc".to_string(), 280))
        );
    }
}
