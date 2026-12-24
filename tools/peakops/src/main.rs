//! peakops: compute ceilings for the roofline (PLAN.md §4.2, W2).
//!
//! Each kernel is a loop of 24 independent NEON instructions on 24
//! accumulators (enough to cover SDOT's 2-cycle and FMLA's 4-cycle latency
//! on two pipes), with register-only operands:
//! - `sdot`:      SDOT v.4s, v.16b, v.16b      32 int8 ops per instruction
//! - `sdot_lane`: SDOT v.4s, v.16b, v.4b[0]    32 ops (the by-element form)
//! - `fmla_f32`:  FMLA v.4s                     8 flops
//! - `fmla_f16`:  FMLA v.8h                    16 flops
//!
//! `--kernel cost` runs the other instructions of the GEMM's inner loop
//! instead (docs/prefill-q4-plan.md, step 0): `scvtf`, `fcvtl`, `fsub`,
//! `fmul_lane`, `fadd`, `mov`, `movi`. They count 1 op per instruction, so ops
//! per cycle is instructions per cycle: 2.0 means both vector pipes take it,
//! 0.5 means it holds one pipe for two cycles. `all` leaves them out: it
//! stays the set that every campaign's ceilings use.
//!
//! Paper peak per core = 2 instructions/cycle x ops x 2.4 GHz: SDOT 153.6
//! GOP/s, FMLA f32 38.4, f16 76.8. A rep = `iters` loop trips per thread,
//! timed between two barriers; the effective clock (canary) is measured on
//! the same CPUs just before, so the result is also given per cycle.
//! `--pmu` adds per-thread cycles and instructions (IPC).

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use pinfer_lab::args::Args;
use pinfer_lab::{canary, cpus, stats};
use serde_json::{Value, json};

const USAGE: &str =
    "usage: peakops [--kernel sdot|sdot_lane|fmla_f32|fmla_f16|all|cost] [--threads 1,2,3,4]
               [--ms 300] [--reps 5] [--pmu]";

const NOMINAL_GHZ: f64 = 2.4;
const ISSUE_PER_CYCLE: f64 = 2.0;
const ACCUMULATORS: u64 = 24;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    Sdot,
    SdotLane,
    FmlaF32,
    FmlaF16,
    Scvtf,
    Fcvtl,
    Fsub,
    FmulLane,
    Fadd,
    Mov,
    Movi,
}

impl Kernel {
    const ALL: [Kernel; 4] = [
        Kernel::Sdot,
        Kernel::SdotLane,
        Kernel::FmlaF32,
        Kernel::FmlaF16,
    ];

    const COST: [Kernel; 7] = [
        Kernel::Scvtf,
        Kernel::Fcvtl,
        Kernel::Fsub,
        Kernel::FmulLane,
        Kernel::Fadd,
        Kernel::Mov,
        Kernel::Movi,
    ];

    fn parse(s: &str) -> Result<Vec<Kernel>, String> {
        let mut out = Vec::new();
        for x in s.split(',') {
            match x {
                "all" => out.extend(Kernel::ALL),
                "cost" => out.extend(Kernel::COST),
                _ => out.push(
                    Kernel::ALL
                        .into_iter()
                        .chain(Kernel::COST)
                        .find(|k| k.name() == x)
                        .ok_or_else(|| format!("--kernel {x:?}\n{USAGE}"))?,
                ),
            }
        }
        Ok(out)
    }

    fn name(self) -> &'static str {
        match self {
            Kernel::Sdot => "sdot",
            Kernel::SdotLane => "sdot_lane",
            Kernel::FmlaF32 => "fmla_f32",
            Kernel::FmlaF16 => "fmla_f16",
            Kernel::Scvtf => "scvtf",
            Kernel::Fcvtl => "fcvtl",
            Kernel::Fsub => "fsub",
            Kernel::FmulLane => "fmul_lane",
            Kernel::Fadd => "fadd",
            Kernel::Mov => "mov",
            Kernel::Movi => "movi",
        }
    }

    /// Arithmetic ops per instruction (a multiply-add counts as 2).
    fn ops(self) -> f64 {
        match self {
            Kernel::Sdot | Kernel::SdotLane => 32.0,
            Kernel::FmlaF32 => 8.0,
            Kernel::FmlaF16 => 16.0,
            _ => 1.0,
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Kernel::Sdot | Kernel::SdotLane => "GOP/s",
            Kernel::FmlaF32 | Kernel::FmlaF16 => "GFLOP/s",
            _ => "Ginst/s",
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::Kernel;
    use core::arch::asm;

    pub const ISA: &str = "neon-asm";

    macro_rules! rep24 {
        ($pre:literal, $post:literal) => {
            concat!(
                $pre, "0", $post, "\n", $pre, "1", $post, "\n", $pre, "2", $post, "\n", $pre, "3",
                $post, "\n", $pre, "4", $post, "\n", $pre, "5", $post, "\n", $pre, "6", $post,
                "\n", $pre, "7", $post, "\n", $pre, "8", $post, "\n", $pre, "9", $post, "\n", $pre,
                "10", $post, "\n", $pre, "11", $post, "\n", $pre, "12", $post, "\n", $pre, "13",
                $post, "\n", $pre, "14", $post, "\n", $pre, "15", $post, "\n", $pre, "16", $post,
                "\n", $pre, "17", $post, "\n", $pre, "18", $post, "\n", $pre, "19", $post, "\n",
                $pre, "20", $post, "\n", $pre, "21", $post, "\n", $pre, "22", $post, "\n", $pre,
                "23", $post, "\n",
            )
        };
    }

    macro_rules! kernel {
        ($name:ident, $feat:literal, $init24:literal, $init25:literal, $body:expr) => {
            /// # Safety
            /// The CPU must support the target feature.
            #[target_feature(enable = $feat)]
            unsafe fn $name(iters: u64) {
                // SAFETY: register-only asm (no memory, no stack); the
                // feature is enabled for this function and checked by
                // `supported` before any call.
                unsafe {
                    asm!(
                        rep24!("movi v", ".16b, #0"),
                        $init24,
                        $init25,
                        "2:",
                        $body,
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) iters.max(1) => _,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        out("v24") _, out("v25") _,
                        options(nomem, nostack),
                    );
                }
            }
        };
    }

    kernel!(
        sdot,
        "dotprod",
        "movi v24.16b, #1",
        "movi v25.16b, #2",
        rep24!("sdot v", ".4s, v24.16b, v25.16b")
    );
    kernel!(
        sdot_lane,
        "dotprod",
        "movi v24.16b, #1",
        "movi v25.16b, #2",
        rep24!("sdot v", ".4s, v24.16b, v25.4b[0]")
    );
    // Zero operands keep every value finite and normal.
    kernel!(
        fmla_f32,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("fmla v", ".4s, v24.4s, v25.4s")
    );
    kernel!(
        fmla_f16,
        "fp16",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("fmla v", ".8h, v24.8h, v25.8h")
    );
    // Every instruction writes its own register and reads only v24 and v25,
    // so none waits for another: the rate is the throughput.
    kernel!(
        scvtf,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("scvtf v", ".4s, v24.4s")
    );
    kernel!(
        fcvtl,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("fcvtl v", ".4s, v24.4h")
    );
    kernel!(
        fsub,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("fsub v", ".4s, v24.4s, v25.4s")
    );
    kernel!(
        fmul_lane,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("fmul v", ".4s, v24.4s, v25.s[0]")
    );
    kernel!(
        fadd,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("fadd v", ".4s, v24.4s, v25.4s")
    );
    kernel!(
        mov,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("mov v", ".16b, v24.16b")
    );
    kernel!(
        movi,
        "neon",
        "movi v24.16b, #0",
        "movi v25.16b, #0",
        rep24!("movi v", ".4s, #0")
    );

    pub fn supported(k: Kernel) -> bool {
        match k {
            Kernel::Sdot | Kernel::SdotLane => std::arch::is_aarch64_feature_detected!("dotprod"),
            Kernel::FmlaF16 => std::arch::is_aarch64_feature_detected!("fp16"),
            _ => true,
        }
    }

    pub fn run(k: Kernel, iters: u64) {
        assert!(supported(k), "{} not supported on this CPU", k.name());
        // SAFETY: the feature was just checked.
        unsafe {
            match k {
                Kernel::Sdot => sdot(iters),
                Kernel::SdotLane => sdot_lane(iters),
                Kernel::FmlaF32 => fmla_f32(iters),
                Kernel::FmlaF16 => fmla_f16(iters),
                Kernel::Scvtf => scvtf(iters),
                Kernel::Fcvtl => fcvtl(iters),
                Kernel::Fsub => fsub(iters),
                Kernel::FmulLane => fmul_lane(iters),
                Kernel::Fadd => fadd(iters),
                Kernel::Mov => mov(iters),
                Kernel::Movi => movi(iters),
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod imp {
    use super::Kernel;

    pub const ISA: &str = "portable";

    pub fn supported(_: Kernel) -> bool {
        true
    }

    /// A stand-in so the tool runs (meaninglessly) off the Pi.
    pub fn run(_: Kernel, iters: u64) {
        let mut acc = [0i32; 24];
        for i in 0..iters {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = a.wrapping_add((i as i32) ^ (j as i32));
            }
            std::hint::black_box(&mut acc);
        }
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

#[cfg(target_os = "linux")]
mod pmu {
    use pinfer_lab::perf;

    pub struct Pmu(Vec<(String, std::io::Result<perf::Counter>)>);

    impl Pmu {
        pub fn open() -> Pmu {
            let ev = perf::default_events()
                .into_iter()
                .take(2)
                .collect::<Vec<_>>();
            Pmu(perf::open_this_thread(&ev))
        }

        /// (cycles, instructions)
        pub fn read(&self) -> Option<(u64, u64)> {
            let r = perf::read_all(&self.0);
            Some((r.first()?.1?.value, r.get(1)?.1?.value))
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

        pub fn read(&self) -> Option<(u64, u64)> {
            None
        }
    }
}

struct Config {
    ms: f64,
    reps: usize,
    pmu: bool,
}

fn run_one(k: Kernel, set: &[usize], cfg: &Config) -> Result<Value, String> {
    if !imp::supported(k) {
        return Err(format!("{} is not supported on this CPU", k.name()));
    }
    let t = set.len();
    let canary_ghz = canary::on_cpus(set, 5, 4000);
    let barrier = Arc::new(Barrier::new(t + 1));
    let iters = Arc::new(AtomicU64::new(1000));
    let quit = Arc::new(AtomicBool::new(false));
    let handles: Vec<_> = set
        .iter()
        .map(|&cpu| {
            let (barrier, iters, quit) = (barrier.clone(), iters.clone(), quit.clone());
            let want = cfg.pmu;
            std::thread::spawn(move || {
                let _ = cpus::pin_current_thread(&[cpu]);
                let counters = want.then(pmu::Pmu::open);
                let mut per_rep = Vec::new();
                loop {
                    barrier.wait();
                    if quit.load(Ordering::SeqCst) {
                        break;
                    }
                    let before = counters.as_ref().and_then(pmu::Pmu::read);
                    imp::run(k, iters.load(Ordering::SeqCst));
                    let after = counters.as_ref().and_then(pmu::Pmu::read);
                    per_rep.push(before.zip(after).map(|(b, a)| (a.0 - b.0, a.1 - b.1)));
                    barrier.wait();
                }
                per_rep
            })
        })
        .collect();
    let timed = |n: u64| {
        iters.store(n, Ordering::SeqCst);
        barrier.wait();
        let t0 = Instant::now();
        barrier.wait();
        t0.elapsed().as_secs_f64()
    };
    let mut untimed = 0;
    let mut n = 1000u64;
    let n = loop {
        let s = timed(n);
        untimed += 1;
        if s * 1e3 >= cfg.ms / 8.0 || n >= 1 << 40 {
            break ((cfg.ms / 1e3 / s * n as f64).ceil() as u64).max(1);
        }
        n *= 8;
    };
    timed(n);
    untimed += 1;
    let rep_s: Vec<f64> = (0..cfg.reps).map(|_| timed(n)).collect();
    quit.store(true, Ordering::SeqCst);
    barrier.wait();
    let pmu_reps: Vec<Vec<Option<(u64, u64)>>> = handles
        .into_iter()
        .map(|h| h.join().map_err(|_| "worker panicked".to_string()))
        .collect::<Result<_, _>>()?;

    let ops_per_rep = t as f64 * n as f64 * ACCUMULATORS as f64 * k.ops();
    let gops: Vec<f64> = rep_s.iter().map(|s| ops_per_rep / s / 1e9).collect();
    let med = stats::median(&gops);
    let paper_peak = t as f64 * ISSUE_PER_CYCLE * k.ops() * NOMINAL_GHZ;
    let min_ghz = canary::min_ghz(&canary_ghz);
    let mut rec = json!({
        "tool": "peakops",
        "kernel": k.name(),
        "isa": imp::ISA,
        "unit": k.unit(),
        "threads": t,
        "cpus": set,
        "iters": n,
        "instr_per_iter": ACCUMULATORS,
        "ops_per_instr": k.ops(),
        "reps": cfg.reps,
        "rep_s": rep_s,
        "gops": gops,
        "gops_median": med,
        "gops_best": stats::max(&gops),
        "gops_per_core_median": med / t as f64,
        "paper_peak_gops": paper_peak,
        "pct_of_paper_peak": 100.0 * med / paper_peak,
        "canary_ghz": canary_ghz,
        "ops_per_cycle_per_core": min_ghz.map(|g| med / t as f64 / g),
        "pct_of_peak_at_canary_clock": min_ghz.map(|g| 100.0 * med / (t as f64 * ISSUE_PER_CYCLE * k.ops() * g)),
        "kernel_release": kernel_release(),
        "unix_ms": pinfer_lab::timefmt::now_unix_ms(),
    });
    if cfg.pmu {
        let mut ipc = Vec::new();
        let mut ghz = Vec::new();
        for (r, s) in rep_s.iter().enumerate() {
            for th in &pmu_reps {
                if let Some(Some((cyc, ins))) = th.get(untimed + r)
                    && *cyc > 0
                {
                    ipc.push(*ins as f64 / *cyc as f64);
                    ghz.push(*cyc as f64 / s / 1e9);
                }
            }
        }
        rec["ipc_median"] = json!((!ipc.is_empty()).then(|| stats::median(&ipc)));
        rec["pmu_ghz_median"] = json!((!ghz.is_empty()).then(|| stats::median(&ghz)));
    }
    Ok(rec)
}

fn run() -> Result<(), String> {
    let valued = ["kernel", "threads", "ms", "reps"];
    let a = Args::parse(std::env::args().skip(1), &valued)?;
    if let Some(u) = a.unknown(&[&valued[..], &["pmu"]].concat()) {
        return Err(format!("unknown flag --{u}"));
    }
    let kernels = Kernel::parse(a.get("kernel").unwrap_or("all"))?;
    let threads: Vec<u32> = a
        .get("threads")
        .unwrap_or("1,2,3,4")
        .split(',')
        .map(|t| t.parse().map_err(|_| format!("--threads {t:?}")))
        .collect::<Result<_, _>>()?;
    let cfg = Config {
        ms: a.num("ms")?.unwrap_or(300.0),
        reps: a.num("reps")?.unwrap_or(5).max(1),
        pmu: a.has("pmu"),
    };
    for &k in &kernels {
        for &t in &threads {
            let rec = run_one(k, &cpus::default_cpuset(t), &cfg)?;
            eprintln!(
                "{:<9} T={t}: {:>8.1} {} ({:.1} % of paper peak, {:.2} ops/cycle/core)",
                k.name(),
                rec["gops_median"].as_f64().unwrap_or(0.0),
                k.unit(),
                rec["pct_of_paper_peak"].as_f64().unwrap_or(0.0),
                rec["ops_per_cycle_per_core"].as_f64().unwrap_or(f64::NAN)
            );
            println!("{rec}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("peakops: {e}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_runs() {
        let cfg = Config {
            ms: 2.0,
            reps: 1,
            pmu: false,
        };
        for k in Kernel::ALL.into_iter().chain(Kernel::COST) {
            let r = run_one(k, &[0], &cfg).unwrap();
            assert!(r["gops_median"].as_f64().unwrap() > 0.0, "{}", k.name());
        }
        assert_eq!(
            Kernel::parse("sdot,fmla_f16").unwrap(),
            [Kernel::Sdot, Kernel::FmlaF16]
        );
        let c = Kernel::parse("sdot,cost").unwrap();
        assert_eq!((c.len(), c[0], c[1]), (8, Kernel::Sdot, Kernel::Scvtf));
        assert_eq!(Kernel::parse("all").unwrap(), Kernel::ALL);
        assert!(Kernel::parse("nope").is_err());
    }
}
