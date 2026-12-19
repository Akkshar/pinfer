//! CPU sets and thread pinning (PLAN.md §3.5).
//!
//! The default sets leave CPU0 for last because every eth0 interrupt lands
//! on CPU0 (measured in another project on this Pi): T=1 {3}, T=2 {2,3}, T=3 {1,2,3}, T=4 {0..3}.

/// The default CPU set for `threads` workers.
pub fn default_cpuset(threads: u32) -> Vec<usize> {
    match threads {
        1 => vec![3],
        2 => vec![2, 3],
        3 => vec![1, 2, 3],
        4 => vec![0, 1, 2, 3],
        n => (0..n as usize).collect(),
    }
}

/// Parse "2,3" or "0-3" or "1,3-4" into a sorted CPU list.
pub fn parse_cpulist(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let a: usize = a.parse().map_err(|_| format!("bad cpu range: {part}"))?;
            let b: usize = b.parse().map_err(|_| format!("bad cpu range: {part}"))?;
            if a > b {
                return Err(format!("bad cpu range: {part}"));
            }
            out.extend(a..=b);
        } else {
            out.push(part.parse().map_err(|_| format!("bad cpu: {part}"))?);
        }
    }
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        return Err("empty cpu list".into());
    }
    Ok(out)
}

/// A CPU list as a hex mask, as llama.cpp's `--cpu-mask` takes it ("0xc").
pub fn hex_mask(cpus: &[usize]) -> String {
    let mask: u128 = cpus.iter().fold(0, |m, &c| m | (1u128 << c));
    format!("0x{mask:x}")
}

/// A CPU affinity mask with the layout of glibc/musl `cpu_set_t` (1024 bits).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuMask(pub [u64; 16]);

impl CpuMask {
    /// The mask with exactly these CPUs set (CPUs >= 1024 are ignored).
    pub fn from_cpus(cpus: &[usize]) -> Self {
        let mut m = [0u64; 16];
        for &c in cpus.iter().filter(|&&c| c < 1024) {
            m[c / 64] |= 1 << (c % 64);
        }
        CpuMask(m)
    }
}

/// Pin the calling thread to `cpus`. A no-op off Linux.
pub fn pin_current_thread(cpus: &[usize]) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let mask = CpuMask::from_cpus(cpus);
        // SAFETY: CpuMask is #[repr(C)] with the size and layout of cpu_set_t
        // (16 x u64 = 1024 bits); pid 0 means the calling thread.
        let r = unsafe {
            libc::sched_setaffinity(
                0,
                std::mem::size_of::<CpuMask>(),
                (&raw const mask).cast::<libc::cpu_set_t>(),
            )
        };
        if r != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpus;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sets_leave_cpu0_last() {
        assert_eq!(default_cpuset(1), vec![3]);
        assert_eq!(default_cpuset(2), vec![2, 3]);
        assert_eq!(default_cpuset(3), vec![1, 2, 3]);
        assert_eq!(default_cpuset(4), vec![0, 1, 2, 3]);
    }

    #[test]
    fn cpulist_and_mask() {
        assert_eq!(parse_cpulist("2,3").unwrap(), vec![2, 3]);
        assert_eq!(parse_cpulist("0-3").unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpulist("3, 1-2,3").unwrap(), vec![1, 2, 3]);
        assert!(parse_cpulist("").is_err());
        assert!(parse_cpulist("3-1").is_err());
        assert_eq!(hex_mask(&[2, 3]), "0xc");
        assert_eq!(hex_mask(&[0, 1, 2, 3]), "0xf");
        assert_eq!(hex_mask(&[3]), "0x8");
        assert_eq!(CpuMask::from_cpus(&[0, 65]).0[..2], [1, 2]);
    }
}
