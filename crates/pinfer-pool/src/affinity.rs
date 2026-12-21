//! CPU affinity of the calling thread (Linux only; elsewhere nothing is
//! pinned).

/// The CPUs the calling thread may run on, ascending.
#[cfg(target_os = "linux")]
pub(crate) fn allowed_cpus() -> Option<Vec<usize>> {
    // SAFETY: an all-zero cpu_set_t is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is valid for writes of the size passed; pid 0 is the
    // calling thread.
    let rc = unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) };
    if rc != 0 {
        return None;
    }
    let cpus: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
        // SAFETY: `i < CPU_SETSIZE`, so the bit is inside the set.
        .filter(|&i| unsafe { libc::CPU_ISSET(i, &set) })
        .collect();
    (!cpus.is_empty()).then_some(cpus)
}

/// Bind the calling thread to `cpus`. Returns whether the kernel accepted it.
#[cfg(target_os = "linux")]
pub(crate) fn pin_current(cpus: &[usize]) -> bool {
    // SAFETY: an all-zero cpu_set_t is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &c in cpus {
        if c >= libc::CPU_SETSIZE as usize {
            return false;
        }
        // SAFETY: `c < CPU_SETSIZE`, so the bit is inside the set.
        unsafe { libc::CPU_SET(c, &mut set) };
    }
    // SAFETY: `set` is valid for reads of the size passed; pid 0 is the
    // calling thread.
    unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn allowed_cpus() -> Option<Vec<usize>> {
    None
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn pin_current(_cpus: &[usize]) -> bool {
    false
}

/// A NUMA memory policy for the calling thread's future page allocations
/// (`set_mempolicy(2)`, no flags, so no MPOL_F_MOF/NUMA hinting changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mempolicy {
    /// The system default (here: the boot-time interleave policy).
    Default,
    /// Interleave over nodes 0..8.
    Interleave,
    /// The node of the CPU that faults the page.
    Local,
    /// Prefer one node (a positive control: it concentrates the pages).
    Preferred(u8),
}

impl Mempolicy {
    /// `default`, `interleave`, `local` or `preferred=N` (N below 64).
    pub fn parse(s: &str) -> Result<Mempolicy, String> {
        match s {
            "default" => Ok(Mempolicy::Default),
            "interleave" => Ok(Mempolicy::Interleave),
            "local" => Ok(Mempolicy::Local),
            _ => s
                .strip_prefix("preferred=")
                .and_then(|n| n.parse::<u8>().ok())
                .filter(|&n| n < 64)
                .map(Mempolicy::Preferred)
                .ok_or_else(|| {
                    format!("expected default, interleave, local or preferred=N, got {s:?}")
                }),
        }
    }
}

/// Apply `p` to the calling thread (Linux only). Pages allocated afterwards by
/// this thread, including file-cache pages it reads in, follow it.
#[cfg(target_os = "linux")]
pub fn set_mempolicy(p: Mempolicy) -> std::io::Result<()> {
    // Linux mode numbers (include/uapi/linux/mempolicy.h).
    const MPOL_DEFAULT: libc::c_long = 0;
    const MPOL_PREFERRED: libc::c_long = 1;
    const MPOL_INTERLEAVE: libc::c_long = 3;
    const MPOL_LOCAL: libc::c_long = 4;
    let (mode, mask): (libc::c_long, libc::c_ulong) = match p {
        Mempolicy::Default => (MPOL_DEFAULT, 0),
        Mempolicy::Interleave => (MPOL_INTERLEAVE, 0xFF),
        Mempolicy::Local => (MPOL_LOCAL, 0),
        Mempolicy::Preferred(n) => (MPOL_PREFERRED, 1 << n),
    };
    let (ptr, max): (*const libc::c_ulong, libc::c_ulong) = if mask == 0 {
        (std::ptr::null(), 0)
    } else {
        (&mask, 64)
    };
    // SAFETY: `ptr` is null with a zero node count, or points to the one
    // c_ulong `mask`, which holds the 64 bits `max` announces.
    let rc = unsafe { libc::syscall(libc::SYS_set_mempolicy, mode, ptr, max) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(target_os = "linux"))]
pub fn set_mempolicy(_p: Mempolicy) -> std::io::Result<()> {
    Err(std::io::Error::other("set_mempolicy needs Linux"))
}

#[cfg(test)]
mod mpol_tests {
    use super::Mempolicy;

    #[test]
    fn parses_the_policies() {
        assert_eq!(Mempolicy::parse("default"), Ok(Mempolicy::Default));
        assert_eq!(Mempolicy::parse("interleave"), Ok(Mempolicy::Interleave));
        assert_eq!(Mempolicy::parse("local"), Ok(Mempolicy::Local));
        assert_eq!(Mempolicy::parse("preferred=3"), Ok(Mempolicy::Preferred(3)));
        assert!(Mempolicy::parse("preferred=64").is_err());
        assert!(Mempolicy::parse("bind").is_err());
    }
}
