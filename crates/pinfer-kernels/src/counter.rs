//! A cheap monotonic tick counter for the per-op profiler: the Arm generic
//! timer `cntvct_el0` (54 MHz on the Pi 5, readable from user space), and
//! nanoseconds from `Instant` elsewhere.

/// Ticks since an arbitrary start; only differences mean anything.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn ticks() -> u64 {
    let v: u64;
    // SAFETY: reading the virtual counter is allowed at EL0 (Linux enables
    // it) and has no side effects.
    unsafe {
        core::arch::asm!("isb", "mrs {v}, cntvct_el0", v = out(reg) v, options(nomem, nostack, preserves_flags));
    }
    v
}

/// Ticks per second of [`ticks`].
#[cfg(target_arch = "aarch64")]
pub fn ticks_hz() -> u64 {
    let v: u64;
    // SAFETY: reading the counter frequency is allowed at EL0 and has no
    // side effects.
    unsafe {
        core::arch::asm!("mrs {v}, cntfrq_el0", v = out(reg) v, options(nomem, nostack, preserves_flags));
    }
    v
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub fn ticks() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[cfg(not(target_arch = "aarch64"))]
pub fn ticks_hz() -> u64 {
    1_000_000_000
}

#[cfg(test)]
mod tests {
    #[test]
    fn ticks_advance() {
        let a = super::ticks();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let b = super::ticks();
        let secs = (b - a) as f64 / super::ticks_hz() as f64;
        assert!((0.004..0.5).contains(&secs), "{secs}");
    }
}
