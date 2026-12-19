//! The clock canary (PLAN.md §4.3 gate 5): a chain of dependent integer adds
//! timed on each CPU before and after a run. An A76 ALU add has 1-cycle
//! latency, so adds per nanosecond is the effective core clock in GHz.

use std::time::Instant;

/// Adds per loop iteration in the asm chain.
const CHAIN: u64 = 100;

/// Run `iters` x 100 dependent adds and return the result (so it is used).
#[cfg(target_arch = "aarch64")]
fn chain(iters: u64) -> u64 {
    let mut x: u64 = 0;
    let mut n = iters.max(1);
    // SAFETY: pure register arithmetic; no memory access, no stack use. The
    // loop ends when n reaches zero (n >= 1 on entry).
    unsafe {
        std::arch::asm!(
            "2:",
            ".rept 100",
            "add {x}, {x}, #1",
            ".endr",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            x = inout(reg) x,
            n = inout(reg) n,
            options(nomem, nostack),
        );
    }
    std::hint::black_box(n);
    x
}

/// Portable stand-in off aarch64: not a clock measurement, only keeps the
/// API usable on the laptop and in x86 CI.
#[cfg(not(target_arch = "aarch64"))]
fn chain(iters: u64) -> u64 {
    let mut x = 0u64;
    for _ in 0..iters.max(1) * CHAIN {
        x = std::hint::black_box(x.wrapping_add(1));
    }
    x
}

/// Effective GHz on the calling thread: the best of `windows` timed windows
/// of about `window_us` each (the best, so an interrupt cannot fake a slow
/// clock).
pub fn effective_ghz(windows: u32, window_us: u64) -> f64 {
    // Size the iteration count from a short probe.
    let probe = 2_000;
    let t = Instant::now();
    std::hint::black_box(chain(probe));
    let ns_per_iter = (t.elapsed().as_nanos() as f64 / probe as f64).max(1.0);
    let iters = ((window_us as f64 * 1e3) / ns_per_iter).max(100.0) as u64;
    let mut best = 0.0f64;
    for _ in 0..windows.max(1) {
        let t = Instant::now();
        std::hint::black_box(chain(iters));
        let ns = t.elapsed().as_nanos().max(1) as f64;
        best = best.max((iters * CHAIN) as f64 / ns);
    }
    best
}

/// Run the canary pinned to each CPU in turn: `(cpu, GHz)` pairs. A CPU that
/// cannot be pinned (it does not exist) reports NaN.
pub fn on_cpus(cpus: &[usize], windows: u32, window_us: u64) -> Vec<(usize, f64)> {
    cpus.iter()
        .map(|&cpu| {
            let ghz = std::thread::spawn(move || match crate::cpus::pin_current_thread(&[cpu]) {
                Ok(()) => effective_ghz(windows, window_us),
                Err(_) => f64::NAN,
            })
            .join()
            .unwrap_or(f64::NAN);
            (cpu, ghz)
        })
        .collect()
}

/// The lowest GHz over the CPUs (NaN entries ignored); None if none measured.
pub fn min_ghz(results: &[(usize, f64)]) -> Option<f64> {
    results
        .iter()
        .map(|&(_, g)| g)
        .filter(|g| g.is_finite())
        .reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canary_runs_and_is_positive() {
        let g = effective_ghz(2, 200);
        assert!(g.is_finite() && g > 0.0, "{g}");
        assert_eq!(min_ghz(&[(0, 2.4), (1, f64::NAN), (2, 2.3)]), Some(2.3));
        assert_eq!(min_ghz(&[(0, f64::NAN)]), None);
    }
}
