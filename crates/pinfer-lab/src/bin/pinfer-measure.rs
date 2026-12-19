//! `pinfer-measure`: wrap any command and print one JSON record with wall
//! time, peak RSS (+ anon/file split), user/sys time and PMU counts
//! (PLAN.md §4.1). Exits with the child's exit code.
//!
//!   pinfer-measure [--cpus 2,3] [--events default|name=0x19,...]
//!                  [--interval-ms 50] [--timeout-s N] [--out rec.json]
//!                  [--stdout f] [--stderr f] -- <cmd> [args...]

use std::process::ExitCode;

#[cfg(target_os = "linux")]
fn run() -> Result<i32, String> {
    use pinfer_lab::{args::Args, cpus, measure, perf};
    use std::time::Duration;

    let a = Args::parse(
        std::env::args().skip(1),
        &[
            "cpus",
            "events",
            "interval-ms",
            "timeout-s",
            "out",
            "stdout",
            "stderr",
        ],
    )?;
    if let Some(u) = a.unknown(&[
        "cpus",
        "events",
        "interval-ms",
        "timeout-s",
        "out",
        "stdout",
        "stderr",
    ]) {
        return Err(format!("unknown flag --{u}"));
    }
    if a.rest.is_empty() {
        return Err("usage: pinfer-measure [options] -- <cmd> [args...]".into());
    }
    measure::install_stop_handler();
    let opts = measure::Options {
        argv: a.rest.clone(),
        env: measure::env_with(&Default::default()),
        cpus: a.get("cpus").map(cpus::parse_cpulist).transpose()?,
        stdout: a.get("stdout").map(Into::into),
        stderr: a.get("stderr").map(Into::into),
        events: perf::parse_events(a.get("events").unwrap_or("default"))?,
        rss_interval: Duration::from_millis(a.num("interval-ms")?.unwrap_or(50)),
        timeout: a.num::<u64>("timeout-s")?.map(Duration::from_secs),
    };
    let o = measure::run(&opts).map_err(|e| format!("{}: {e}", a.rest[0]))?;
    let json = serde_json::to_string_pretty(&o).map_err(|e| e.to_string())?;
    match a.get("out") {
        Some(p) => std::fs::write(p, json + "\n").map_err(|e| format!("{p}: {e}"))?,
        None => eprintln!("{json}"),
    }
    Ok(o.exit_code.unwrap_or(128 + o.signal.unwrap_or(0)))
}

#[cfg(not(target_os = "linux"))]
fn run() -> Result<i32, String> {
    Err("pinfer-measure needs Linux".into())
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(e) => {
            eprintln!("pinfer-measure: {e}");
            ExitCode::from(125)
        }
    }
}
