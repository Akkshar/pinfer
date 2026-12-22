//! `pinfer-lab`: the Pi-side measurement CLI (PLAN.md §4, §7.3).

use std::path::PathBuf;
use std::process::ExitCode;

use pinfer_lab::args::Args;
use pinfer_lab::schedule;
use pinfer_lab::spec::Spec;

const USAGE: &str = "\
usage:
  pinfer-lab campaign plan <spec.toml> [--runs <campaign dir>]
  pinfer-lab campaign run <spec.toml> [--out <dir>] [--laptop-utc <ms>] [--spec-git <commit>]
        [--spec-blob-sha256 <hex>] [--spec-dirty] [--not-before <laptop utc ms>]
        [--stop-by <laptop utc ms>] [--lock-wait-min <m>] [--env-snapshot <path>]
        pilot-only: [--no-benchmode] [--skip-ceilings] [--max-runs <n>]
  pinfer-lab pmu-calibrate --membw <bin> [--out <dir>] [--size 512m] [--repeats 3]
        [--laptop-utc <ms>] [--lock-wait-min <m>]
  pinfer-lab thermal [--seconds <n>]      print 1 Hz sensor samples (CSV)
  pinfer-lab canary [--cpus 0,1,2,3]      effective GHz per CPU
  pinfer-lab lock status
";

const VALUED: &[&str] = &[
    "runs",
    "out",
    "laptop-utc",
    "spec-git",
    "spec-blob-sha256",
    "not-before",
    "stop-by",
    "lock-wait-min",
    "env-snapshot",
    "max-runs",
    "membw",
    "size",
    "repeats",
    "seconds",
    "cpus",
];

fn main() -> ExitCode {
    let args = match Args::parse(std::env::args().skip(1), VALUED) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pinfer-lab: {e}");
            ExitCode::FAILURE
        }
    }
}

fn plan(args: &Args) -> Result<(), String> {
    let path = args.pos.get(2).ok_or(USAGE)?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let spec = Spec::parse(&text)?;
    let slots = schedule::schedule(&spec);
    let combos = schedule::combos(&spec);
    let c = &spec.campaign;
    println!(
        "{} ({}): {} combos x {} rounds = {} runs; tests {:?}; expect_kernel {:?}",
        c.name,
        c.kind,
        combos.len(),
        c.n,
        slots.len(),
        spec.matrix.tests,
        c.expect_kernel
    );
    let valid: std::collections::HashSet<String> = match args.get("runs") {
        Some(d) => std::fs::read_to_string(PathBuf::from(d).join("runs.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|v| v["verdict"]["valid"].as_bool() == Some(true))
            .filter_map(|v| v["run_id"].as_str().map(String::from))
            .collect(),
        None => Default::default(),
    };
    for s in &slots {
        let e = &spec.engines[s.combo.engine];
        println!(
            "{:>3} {:<44} {} cpus={:?}{}",
            s.index,
            s.run_id,
            e.pinning,
            spec.cpuset(s.combo.threads),
            if valid.contains(&s.run_id) {
                "  [valid]"
            } else {
                ""
            }
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn linux(args: &Args) -> Result<(), String> {
    use pinfer_lab::{calib, campaign, canary, cpus, lock, thermal};
    use std::time::{Duration, Instant};

    let cmd: Vec<&str> = args.pos.iter().map(String::as_str).collect();
    let home = campaign::home();
    let lock_wait = Duration::from_secs(60 * args.num::<u64>("lock-wait-min")?.unwrap_or(0));
    match cmd.as_slice() {
        ["campaign", "run", spec] => {
            let a = campaign::RunArgs {
                spec_path: PathBuf::from(spec),
                out_root: args
                    .get("out")
                    .map_or_else(|| PathBuf::from(&home).join("pi-infer/runs"), PathBuf::from),
                laptop_utc_ms: args.num("laptop-utc")?,
                spec_git: args.get("spec-git").map(String::from),
                spec_blob_sha256: args.get("spec-blob-sha256").map(String::from),
                spec_dirty: args.has("spec-dirty"),
                not_before_laptop_ms: args.num("not-before")?,
                stop_by_laptop_ms: args.num("stop-by")?,
                lock_wait,
                no_benchmode: args.has("no-benchmode"),
                skip_ceilings: args.has("skip-ceilings"),
                max_runs: args.num("max-runs")?,
                env_snapshot: args.get("env-snapshot").map(PathBuf::from),
            };
            let summary = campaign::run_campaign(&a)?;
            println!("{summary}");
            Ok(())
        }
        ["pmu-calibrate"] => {
            let a = calib::CalibArgs {
                membw: PathBuf::from(args.get("membw").ok_or("--membw <bin> is required")?),
                out: args.get("out").map(PathBuf::from),
                size: args.get("size").unwrap_or("512m").to_string(),
                repeats: args.num("repeats")?.unwrap_or(3),
                laptop_utc_ms: args.num("laptop-utc")?,
                lock_wait,
            };
            println!("{}", calib::run(&a)?);
            Ok(())
        }
        ["thermal"] => {
            let secs = args.num::<u64>("seconds")?.unwrap_or(5);
            let s = thermal::Sensors::discover();
            eprintln!("firmware source: {}", s.firmware_source());
            println!("{}", thermal::Sample::CSV_HEADER);
            let base = Instant::now();
            for _ in 0..secs {
                println!("{}", s.sample(base, "-").csv());
                std::thread::sleep(Duration::from_secs(1));
            }
            Ok(())
        }
        ["canary"] => {
            let list = match args.get("cpus") {
                Some(c) => cpus::parse_cpulist(c)?,
                None => (0..std::thread::available_parallelism().map_or(4, |n| n.get())).collect(),
            };
            for (cpu, ghz) in canary::on_cpus(&list, 5, 4000) {
                println!("cpu{cpu} {ghz:.3} GHz");
            }
            Ok(())
        }
        ["lock", "status"] => {
            match lock::holder() {
                Some(h) => println!("held: {h}"),
                None => println!("free"),
            }
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

fn run(args: &Args) -> Result<(), String> {
    if let Some(u) =
        args.unknown(&[VALUED, &["spec-dirty", "no-benchmode", "skip-ceilings"]].concat())
    {
        return Err(format!("unknown flag --{u}\n{USAGE}"));
    }
    match args.pos.first().map(String::as_str) {
        Some("campaign") if args.pos.get(1).map(String::as_str) == Some("plan") => plan(args),
        None => Err(USAGE.into()),
        #[cfg(target_os = "linux")]
        Some(_) => linux(args),
        #[cfg(not(target_os = "linux"))]
        Some(_) => Err("this command needs Linux (the Pi)".into()),
    }
}
