//! `pinfer-lab pmu-calibrate`: how many DRAM bytes one PMU event stands for
//! (PLAN.md §4.1, W2), measured against membw's known traffic.
//!
//! Differential method: run membw `--passes 2` and `--passes 12` (one rep)
//! under the measure wrapper with the default counters. Start-up, page
//! touching and exit cost the same in both, so
//! `bytes/event = (bytes12 - bytes2) / (events12 - events2)`.
//! Read and copy kernels, T = 1 and 4, a DRAM-sized working set, `repeats`
//! times each. membw's own in-process `--pmu` numbers (per-thread counters
//! around each rep) are recorded alongside as a cross-check.
//!
//! Counts are user-space only (perf_event_paranoid = 2) and per process, so
//! other processes cannot inflate them; the lock is still taken because the
//! run would perturb anyone else's timing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};

use crate::campaign::{Clock, append_jsonl, home};
use crate::measure::{self, Options, Outcome};
use crate::{cpus, lock, perf, stats, timefmt};

pub struct CalibArgs {
    pub membw: PathBuf,
    pub out: Option<PathBuf>,
    pub size: String,
    pub repeats: u32,
    pub laptop_utc_ms: Option<i64>,
    pub lock_wait: Duration,
}

fn all_cpus() -> Vec<usize> {
    (0..std::thread::available_parallelism().map_or(4, |n| n.get())).collect()
}

/// Run membw once under the wrapper; returns (its last JSON record, outcome).
fn membw(
    a: &CalibArgs,
    dir: &Path,
    stem: &str,
    extra: &[&str],
    events: &[perf::EventSpec],
) -> Result<(Value, Outcome), String> {
    let mut argv = vec![a.membw.to_string_lossy().into_owned()];
    argv.extend(extra.iter().map(|s| s.to_string()));
    let out = dir.join(format!("logs/{stem}.jsonl"));
    let opts = Options {
        argv,
        env: measure::env_with(&BTreeMap::new()),
        cpus: Some(all_cpus()),
        stdout: Some(out.clone()),
        stderr: Some(dir.join(format!("logs/{stem}.err"))),
        events: events.to_vec(),
        rss_interval: Duration::from_millis(200),
        timeout: Some(Duration::from_secs(900)),
    };
    let o = measure::run(&opts).map_err(|e| format!("membw: {e}"))?;
    if !o.ok() {
        return Err(format!(
            "membw {stem}: exit {:?} signal {:?}",
            o.exit_code, o.signal
        ));
    }
    let text = fs::read_to_string(&out).map_err(|e| e.to_string())?;
    let rec = text
        .lines()
        .rev()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|v| v.get("bytes_per_rep").is_some())
        .ok_or_else(|| format!("membw {stem}: no record in its output"))?;
    Ok((rec, o))
}

pub fn run(a: &CalibArgs) -> Result<String, String> {
    measure::install_stop_handler();
    let pi = timefmt::now_unix_ms();
    let clock = Clock {
        offset_ms: a.laptop_utc_ms.map(|l| l - pi),
    };
    let stamp = clock.laptop(pi).unwrap_or(pi);
    let dir = a.out.clone().unwrap_or_else(|| {
        PathBuf::from(home()).join(format!(
            "pi-infer/runs/pmu-calib-{}",
            timefmt::compact_utc(stamp)
        ))
    });
    fs::create_dir_all(dir.join("logs")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let _ = cpus::pin_current_thread(&[0]);
    let lock = lock::acquire_wait("pmu-calibrate", a.lock_wait).map_err(|e| e.to_string())?;
    let out = dir.join("calib.jsonl");
    let io = |e: std::io::Error| e.to_string();
    append_jsonl(
        &out,
        &json!({
            "type": "meta",
            "start": clock.stamp(),
            "clock_offset_ms": clock.offset_ms,
            "kernel": crate::procfs::kernel_release(),
            "boot_id": crate::procfs::boot_id(),
            "lock": lock.line(),
            "membw": a.membw,
            "size": a.size,
            "repeats": a.repeats,
            "method": "differential: membw --reps 1 --passes 12 minus --passes 2, under pinfer-measure counters",
        }),
    )
    .map_err(io)?;

    let events = perf::default_events();
    let mut ratios: BTreeMap<(String, u32, String), Vec<f64>> = BTreeMap::new();
    for kernel in ["read", "copy"] {
        for t in [1u32, 4] {
            for rep in 1..=a.repeats {
                if measure::STOP.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err("stopped".into());
                }
                let mut runs = Vec::new();
                for passes in [2u32, 12] {
                    let stem = format!("{kernel}-t{t}-r{rep}-p{passes}");
                    let ts = t.to_string();
                    let ps = passes.to_string();
                    let args = [
                        "--kernel",
                        kernel,
                        "--threads",
                        &ts,
                        "--sizes",
                        &a.size,
                        "--reps",
                        "1",
                        "--passes",
                        &ps,
                    ];
                    runs.push(membw(a, &dir, &stem, &args, &events)?);
                }
                let bytes: Vec<f64> = runs
                    .iter()
                    .map(|(r, _)| r["bytes_per_rep"].as_f64().unwrap_or(f64::NAN))
                    .collect();
                let dbytes = bytes[1] - bytes[0];
                let mut counts = BTreeMap::new();
                let mut per_event = BTreeMap::new();
                let mut multiplexed = false;
                for ev in &events {
                    let c: Vec<Option<u64>> = runs
                        .iter()
                        .map(|(_, o)| o.pmu.get(&ev.name).and_then(|p| p.value))
                        .collect();
                    multiplexed |= runs
                        .iter()
                        .any(|(_, o)| o.pmu.get(&ev.name).is_some_and(|p| p.multiplexed));
                    if let [Some(c2), Some(c12)] = c[..]
                        && c12 > c2
                    {
                        let r = dbytes / (c12 - c2) as f64;
                        per_event.insert(ev.name.clone(), r);
                        ratios
                            .entry((kernel.to_string(), t, ev.name.clone()))
                            .or_default()
                            .push(r);
                    }
                    counts.insert(ev.name.clone(), c);
                }
                append_jsonl(
                    &out,
                    &json!({
                        "type": "differential",
                        "kernel": kernel,
                        "threads": t,
                        "repeat": rep,
                        "passes": [2, 12],
                        "bytes": bytes,
                        "counts": counts,
                        "bytes_per_event": per_event,
                        "multiplexed": multiplexed,
                        "measure": runs.iter().map(|(_, o)| o).collect::<Vec<_>>(),
                    }),
                )
                .map_err(io)?;
            }
            // Cross-check: membw's own per-thread counters around each rep.
            let ts = t.to_string();
            let stem = format!("inproc-{kernel}-t{t}");
            let args = [
                "--kernel",
                kernel,
                "--threads",
                &ts,
                "--sizes",
                &a.size,
                "--reps",
                "3",
                "--passes",
                "4",
                "--pmu",
            ];
            let (rec, _) = membw(a, &dir, &stem, &args, &[])?;
            append_jsonl(
                &out,
                &json!({ "type": "inprocess", "kernel": kernel, "threads": t, "membw": rec }),
            )
            .map_err(io)?;
        }
    }

    let mut lines = vec![format!("pmu-calibrate -> {}", out.display())];
    for ((k, t, ev), v) in &ratios {
        let med = stats::median(v);
        append_jsonl(
            &out,
            &json!({ "type": "summary", "kernel": k, "threads": t, "event": ev, "bytes_per_event_median": med, "n": v.len(), "values": v }),
        )
        .map_err(io)?;
        lines.push(format!(
            "{k:<5} T={t} {ev:<18} {med:>10.2} B/event (n={})",
            v.len()
        ));
    }
    append_jsonl(&out, &json!({ "type": "end", "end": clock.stamp() })).map_err(io)?;
    drop(lock);
    Ok(lines.join("\n"))
}
