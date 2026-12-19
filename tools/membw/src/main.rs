//! membw: memory-bandwidth ceilings for the roofline (PLAN.md §4.2, W2).
//!
//! Kernels (NEON asm on aarch64, portable loops elsewhere):
//! - `read`:  ldp q x4 per 128 B, nothing computed;
//! - `copy`:  a[i] = b[i], ldp/stp 128 B per iteration;
//! - `triad`: a[i] = b[i] + s * c[i] in f32 (fmla), 32 B per array per iteration.
//!
//! `--sizes` is the TOTAL working set across threads; each thread gets
//! size/T in its own 4 KiB-aligned buffers, written once before timing.
//! Bytes counted follow STREAM: every byte an instruction reads or writes,
//! once (write-allocate traffic is not counted), so one pass moves exactly
//! the working set. GB/s = 1e9 bytes/s. A rep = `passes` passes timed
//! between two barriers; passes are chosen so a rep lasts >= --min-rep-ms
//! unless `--passes` fixes them. One untimed warm-up rep runs first.
//!
//! Output: one JSON object per (kernel, T, size) on stdout; a summary line
//! per object on stderr.

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use pinfer_lab::args::Args;
use pinfer_lab::{cpus, stats};
use serde_json::{Value, json};

const USAGE: &str = "usage: membw [--kernel read|copy|triad|all] [--threads 1,2,3,4] [--sizes 16k..1g | 32k,1m,512m]
             [--reps 10] [--passes N] [--min-rep-ms 100] [--cpus 2,3 (one T only)] [--pmu]";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    Read,
    Copy,
    Triad,
}

impl Kernel {
    fn parse(s: &str) -> Result<Vec<Kernel>, String> {
        Ok(match s {
            "read" => vec![Kernel::Read],
            "copy" => vec![Kernel::Copy],
            "triad" => vec![Kernel::Triad],
            "all" => vec![Kernel::Read, Kernel::Copy, Kernel::Triad],
            _ => return Err(format!("--kernel {s:?}: read|copy|triad|all")),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Kernel::Read => "read",
            Kernel::Copy => "copy",
            Kernel::Triad => "triad",
        }
    }

    fn arrays(self) -> usize {
        match self {
            Kernel::Read => 1,
            Kernel::Copy => 2,
            Kernel::Triad => 3,
        }
    }
}

/// A 4 KiB-aligned heap buffer, written once so every page is resident.
struct Buf {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: Buf owns its allocation exclusively; it is moved into one worker
// thread and only used there.
unsafe impl Send for Buf {}

impl Buf {
    fn new(bytes: usize, fill: u8) -> Buf {
        let layout = Layout::from_size_align(bytes.max(4096), 4096).expect("layout");
        // SAFETY: layout has non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: ptr is valid for layout.size() bytes; writing faults every
        // page in (calloc'd memory would otherwise map the zero page).
        unsafe { std::ptr::write_bytes(ptr, fill, layout.size()) };
        Buf { ptr, layout }
    }

    #[cfg(test)]
    fn as_f32(&self, n: usize) -> &[f32] {
        assert!(n * 4 <= self.layout.size());
        // SAFETY: in bounds (checked), 4 KiB aligned, initialised bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<f32>(), n) }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: allocated in Buf::new with this layout.
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

/// One pass of `k` over arrays of `n` bytes each (n % 128 == 0, n > 0).
fn pass(k: Kernel, bufs: &[Buf], n: usize, s: f32) {
    debug_assert!(n > 0 && n.is_multiple_of(128) && bufs.len() == k.arrays());
    debug_assert!(bufs.iter().all(|b| b.layout.size() >= n));
    // SAFETY: each buffer holds at least n bytes and n is a positive
    // multiple of 128, which is what the kernels require.
    unsafe {
        match k {
            Kernel::Read => imp::read(bufs[0].ptr, n),
            Kernel::Copy => imp::copy(bufs[1].ptr, bufs[0].ptr, n),
            Kernel::Triad => imp::triad(bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, n, s),
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::asm;

    pub const ISA: &str = "neon-asm";

    /// # Safety
    /// `p..p+n` readable, `n` a positive multiple of 128.
    pub unsafe fn read(p: *const u8, n: usize) {
        // SAFETY: caller contract; the loop reads exactly n bytes from p.
        unsafe {
            asm!(
                "2:",
                "ldp q0, q1, [{p}]",
                "ldp q2, q3, [{p}, #32]",
                "ldp q4, q5, [{p}, #64]",
                "ldp q6, q7, [{p}, #96]",
                "add {p}, {p}, #128",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                p = inout(reg) p => _,
                n = inout(reg) n / 128 => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                options(nostack, readonly),
            );
        }
    }

    /// # Safety
    /// `src` readable and `dst` writable for `n` bytes, no overlap, `n` a
    /// positive multiple of 128.
    pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) {
        // SAFETY: caller contract; reads n bytes at src, writes n at dst.
        unsafe {
            asm!(
                "2:",
                "ldp q0, q1, [{s}], #32",
                "ldp q2, q3, [{s}], #32",
                "ldp q4, q5, [{s}], #32",
                "ldp q6, q7, [{s}], #32",
                "stp q0, q1, [{d}], #32",
                "stp q2, q3, [{d}], #32",
                "stp q4, q5, [{d}], #32",
                "stp q6, q7, [{d}], #32",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                s = inout(reg) src => _,
                d = inout(reg) dst => _,
                n = inout(reg) n / 128 => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                options(nostack),
            );
        }
    }

    /// a = b + s * c over `n` bytes of f32 each.
    ///
    /// # Safety
    /// `a` writable, `b`/`c` readable for `n` bytes, `n` a positive multiple
    /// of 32, `a` not overlapping `b` or `c`.
    pub unsafe fn triad(a: *mut u8, b: *const u8, c: *const u8, n: usize, s: f32) {
        // SAFETY: caller contract; 32 B of each array per iteration.
        unsafe {
            asm!(
                "dup v31.4s, {s:w}",
                "2:",
                "ldp q0, q1, [{b}], #32",
                "ldp q2, q3, [{c}], #32",
                "fmla v0.4s, v2.4s, v31.4s",
                "fmla v1.4s, v3.4s, v31.4s",
                "stp q0, q1, [{a}], #32",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                a = inout(reg) a => _,
                b = inout(reg) b => _,
                c = inout(reg) c => _,
                n = inout(reg) n / 32 => _,
                s = in(reg) s.to_bits(),
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v31") _,
                options(nostack),
            );
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod imp {
    pub const ISA: &str = "portable";

    /// # Safety
    /// `p..p+n` readable, `n` a multiple of 8.
    pub unsafe fn read(p: *const u8, n: usize) {
        // SAFETY: caller contract; the buffer is 4 KiB aligned.
        let w = unsafe { std::slice::from_raw_parts(p.cast::<u64>(), n / 8) };
        let mut acc = [0u64; 8];
        for ch in w.as_chunks::<8>().0 {
            for (a, x) in acc.iter_mut().zip(ch) {
                *a = a.wrapping_add(*x);
            }
        }
        std::hint::black_box(acc);
    }

    /// # Safety
    /// `src`/`dst` valid for `n` bytes, no overlap.
    pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) {
        // SAFETY: caller contract.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, n) };
        std::hint::black_box(dst);
    }

    /// # Safety
    /// `a`/`b`/`c` valid for `n` bytes of f32, `a` not overlapping.
    pub unsafe fn triad(a: *mut u8, b: *const u8, c: *const u8, n: usize, s: f32) {
        // SAFETY: caller contract; buffers are 4 KiB aligned.
        let (a, b, c) = unsafe {
            (
                std::slice::from_raw_parts_mut(a.cast::<f32>(), n / 4),
                std::slice::from_raw_parts(b.cast::<f32>(), n / 4),
                std::slice::from_raw_parts(c.cast::<f32>(), n / 4),
            )
        };
        for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
            *a = b + s * c;
        }
        std::hint::black_box(a);
    }
}

#[cfg(target_os = "linux")]
fn kernel_release() -> String {
    pinfer_lab::procfs::kernel_release()
}

#[cfg(not(target_os = "linux"))]
fn kernel_release() -> String {
    "non-linux".into()
}

/// Per-thread PMU deltas per rep: rep -> event -> count.
type PmuReps = Vec<Vec<(String, u64)>>;

#[cfg(target_os = "linux")]
mod pmu {
    use pinfer_lab::perf;

    pub struct Pmu(Vec<(String, std::io::Result<perf::Counter>)>);

    impl Pmu {
        pub fn open() -> Pmu {
            Pmu(perf::open_this_thread(&perf::default_events()))
        }

        pub fn read(&self) -> Vec<(String, u64)> {
            perf::read_all(&self.0)
                .into_iter()
                .filter_map(|(n, r)| Some((n, r?.value)))
                .collect()
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod pmu {
    pub struct Pmu;

    impl Pmu {
        pub fn open() -> Pmu {
            Pmu
        }

        pub fn read(&self) -> Vec<(String, u64)> {
            Vec::new()
        }
    }
}

struct Config {
    reps: usize,
    passes: Option<u64>,
    min_rep_ms: f64,
    pmu: bool,
}

fn run_one(k: Kernel, cpus: &[usize], size: usize, cfg: &Config) -> Result<Value, String> {
    let t = cpus.len();
    let unit = 128 * k.arrays();
    let per_thread = size / t / unit * unit;
    if per_thread == 0 {
        return Err(format!("size {size} too small for {} with T={t}", k.name()));
    }
    let n = per_thread / k.arrays();
    let barrier = Arc::new(Barrier::new(t + 1));
    let passes = Arc::new(AtomicU64::new(1));
    let quit = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for &cpu in cpus {
        let (barrier, passes, quit) = (barrier.clone(), passes.clone(), quit.clone());
        let want_pmu = cfg.pmu;
        handles.push(std::thread::spawn(move || -> PmuReps {
            let _ = cpus::pin_current_thread(&[cpu]);
            let bufs: Vec<Buf> = (0..k.arrays())
                .map(|i| Buf::new(n, 0x3c + i as u8))
                .collect();
            let counters = want_pmu.then(pmu::Pmu::open);
            let mut reps = PmuReps::new();
            loop {
                barrier.wait();
                if quit.load(Ordering::SeqCst) {
                    break;
                }
                let p = passes.load(Ordering::SeqCst);
                let before = counters.as_ref().map(pmu::Pmu::read);
                for _ in 0..p {
                    pass(k, &bufs, n, 3.0);
                }
                if let (Some(pm), Some(b)) = (&counters, before) {
                    let after = pm.read();
                    reps.push(
                        after
                            .into_iter()
                            .zip(b)
                            .map(|((name, x), (_, y))| (name, x.saturating_sub(y)))
                            .collect(),
                    );
                }
                barrier.wait();
            }
            reps
        }));
    }
    let timed_rep = |p: u64| {
        passes.store(p, Ordering::SeqCst);
        barrier.wait();
        let t0 = Instant::now();
        barrier.wait();
        t0.elapsed().as_secs_f64()
    };
    // Calibrate passes (also warms caches and TLBs), then one warm-up rep.
    // Reps run before the timed ones (calibration + warm-up).
    let mut untimed = 1;
    let p = match cfg.passes {
        Some(p) => p.max(1),
        None => {
            let mut p = 1u64;
            loop {
                let s = timed_rep(p);
                untimed += 1;
                if s * 1e3 >= cfg.min_rep_ms / 4.0 || p >= 1 << 40 {
                    break ((cfg.min_rep_ms / 1e3 / s * p as f64).ceil() as u64).max(1);
                }
                p *= 8;
            }
        }
    };
    timed_rep(p);
    let rep_s: Vec<f64> = (0..cfg.reps).map(|_| timed_rep(p)).collect();
    quit.store(true, Ordering::SeqCst);
    barrier.wait();
    let per_thread_reps: Vec<PmuReps> = handles
        .into_iter()
        .map(|h| h.join().map_err(|_| "worker panicked".to_string()))
        .collect::<Result<_, _>>()?;

    let bytes_per_rep = (per_thread * t) as f64 * p as f64;
    let gbps: Vec<f64> = rep_s.iter().map(|s| bytes_per_rep / s / 1e9).collect();
    let mut rec = json!({
        "tool": "membw",
        "kernel": k.name(),
        "isa": imp::ISA,
        "threads": t,
        "cpus": cpus,
        "size_bytes": size,
        "working_set_bytes": per_thread * t,
        "passes": p,
        "reps": cfg.reps,
        "bytes_per_rep": bytes_per_rep,
        "rep_s": rep_s,
        "gbps": gbps,
        "gbps_median": stats::median(&gbps),
        "gbps_best": stats::max(&gbps),
        "units": "GB/s = 1e9 bytes/s; STREAM byte counting",
        "kernel_release": kernel_release(),
        "unix_ms": pinfer_lab::timefmt::now_unix_ms(),
    });
    if cfg.pmu {
        // Skip the untimed reps; sum the threads per rep.
        let mut events: std::collections::BTreeMap<String, Vec<u64>> = Default::default();
        for r in 0..cfg.reps {
            for th in &per_thread_reps {
                for (name, v) in th.get(untimed + r).into_iter().flatten() {
                    let e = events
                        .entry(name.clone())
                        .or_insert_with(|| vec![0; cfg.reps]);
                    e[r] += v;
                }
            }
        }
        let pmu: serde_json::Map<String, Value> = events
            .into_iter()
            .map(|(name, per_rep)| {
                let ratios: Vec<f64> = per_rep
                    .iter()
                    .filter(|&&c| c > 0)
                    .map(|&c| bytes_per_rep / c as f64)
                    .collect();
                let med = (!ratios.is_empty()).then(|| stats::median(&ratios));
                (
                    name,
                    json!({ "per_rep": per_rep, "bytes_per_event_median": med }),
                )
            })
            .collect();
        rec["pmu"] = Value::Object(pmu);
    }
    Ok(rec)
}

fn parse_sizes(s: &str) -> Result<Vec<usize>, String> {
    if let Some((a, b)) = s.split_once("..") {
        let (mut x, hi) = (stats::parse_size(a)?, stats::parse_size(b)?);
        if x == 0 || hi < x {
            return Err(format!("--sizes {s:?}: need 0 < lo <= hi"));
        }
        let mut v = Vec::new();
        while x <= hi {
            v.push(x);
            x *= 2;
        }
        Ok(v)
    } else {
        s.split(',').map(stats::parse_size).collect()
    }
}

fn run() -> Result<(), String> {
    let valued = [
        "kernel",
        "threads",
        "sizes",
        "reps",
        "passes",
        "min-rep-ms",
        "cpus",
    ];
    let a = Args::parse(std::env::args().skip(1), &valued)?;
    if let Some(u) = a.unknown(&[&valued[..], &["pmu"]].concat()) {
        return Err(format!("unknown flag --{u}\n{USAGE}"));
    }
    let kernels = Kernel::parse(a.get("kernel").unwrap_or("all"))?;
    let threads: Vec<u32> = a
        .get("threads")
        .unwrap_or("1,2,3,4")
        .split(',')
        .map(|t| t.parse().map_err(|_| format!("--threads {t:?}")))
        .collect::<Result<_, _>>()?;
    let sizes = parse_sizes(a.get("sizes").unwrap_or("16k..1g"))?;
    let fixed_cpus = a.get("cpus").map(cpus::parse_cpulist).transpose()?;
    if fixed_cpus
        .as_ref()
        .is_some_and(|c| threads.len() != 1 || c.len() != threads[0] as usize)
    {
        return Err("--cpus needs exactly one --threads value with that many CPUs".into());
    }
    let cfg = Config {
        reps: a.num("reps")?.unwrap_or(10).max(1),
        passes: a.num("passes")?,
        min_rep_ms: a.num("min-rep-ms")?.unwrap_or(100.0),
        pmu: a.has("pmu"),
    };
    for &k in &kernels {
        for &t in &threads {
            let set = fixed_cpus
                .clone()
                .unwrap_or_else(|| cpus::default_cpuset(t));
            for &size in &sizes {
                let rec = run_one(k, &set, size, &cfg)?;
                eprintln!(
                    "{:<5} T={t} {:>9}: {:>7.2} GB/s median, {:>7.2} best",
                    k.name(),
                    stats::fmt_size(size),
                    rec["gbps_median"].as_f64().unwrap_or(0.0),
                    rec["gbps_best"].as_f64().unwrap_or(0.0)
                );
                println!("{rec}");
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("membw: {e}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_compute_the_right_thing() {
        let n = 4096;
        let bufs = [Buf::new(n, 0), Buf::new(n, 0x5a)];
        pass(Kernel::Copy, &bufs, n, 0.0);
        // SAFETY: n bytes valid in both.
        let (d, s) = unsafe {
            (
                std::slice::from_raw_parts(bufs[0].ptr, n),
                std::slice::from_raw_parts(bufs[1].ptr, n),
            )
        };
        assert_eq!(d, s);
        pass(Kernel::Read, &bufs[..1], n, 0.0);
    }

    #[test]
    fn triad_values() {
        let n = 1024;
        let bufs = [Buf::new(n, 0), Buf::new(n, 0), Buf::new(n, 0)];
        // SAFETY: n bytes each.
        unsafe {
            for i in 0..n / 4 {
                *bufs[1].ptr.cast::<f32>().add(i) = 1.0;
                *bufs[2].ptr.cast::<f32>().add(i) = 2.0;
            }
        }
        pass(Kernel::Triad, &bufs, n, 3.0);
        assert!(bufs[0].as_f32(n / 4).iter().all(|&x| x == 7.0));
    }

    #[test]
    fn small_run_record() {
        let cfg = Config {
            reps: 2,
            passes: Some(2),
            min_rep_ms: 1.0,
            pmu: false,
        };
        let r = run_one(Kernel::Copy, &[0], 64 * 1024, &cfg).unwrap();
        assert_eq!(r["bytes_per_rep"].as_f64(), Some(2.0 * 64.0 * 1024.0));
        assert_eq!(r["gbps"].as_array().unwrap().len(), 2);
        assert_eq!(parse_sizes("16k..64k").unwrap(), [16384, 32768, 65536]);
    }
}
