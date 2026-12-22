//! The Pi-side campaign runner (PLAN.md §4, §7.3).
//!
//! One session: check the spec and kernel, take `~/pi-lock`, verify the
//! models, switch `pinfer-benchmode` on, start the 1 Hz thermal logger,
//! run the ceilings, then walk the interleaved schedule (resuming from
//! `runs.jsonl`), gating every run, until the campaign is complete, the block
//! cap is reached or a signal arrives. Benchmode goes off and the lock is
//! released on every exit path (drop guards).
//!
//! Raw layout under `<out_root>/<campaign>/`: `manifest.json`, `runs.jsonl`
//! (one record per attempt), `thermal/<session>.csv`, `env/<session>.txt`,
//! `logs/<run_id>-a<k>.{out,err}`, `ceilings/<session>-<phase>-<tool>.jsonl`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::gates::{self, Evidence, Gates};
use crate::measure::{self, Options, STOP};
use crate::schedule::{self, Combo, Slot};
use crate::spec::{Spec, expand_home};
use crate::thermal::{self, Logger, Sample, Sensors};
use crate::{canary, cpus, llama, lock, perf, procfs, timefmt};

pub struct RunArgs {
    pub spec_path: PathBuf,
    pub out_root: PathBuf,
    /// Laptop UTC (ms) when the launcher started us: the Pi clock is wrong.
    pub laptop_utc_ms: Option<i64>,
    /// `<commit>` of the spec as committed (launcher), None if uncommitted.
    pub spec_git: Option<String>,
    pub spec_blob_sha256: Option<String>,
    pub spec_dirty: bool,
    /// Start no earlier than this laptop UTC (ms).
    pub not_before_laptop_ms: Option<i64>,
    /// End the session (end ceilings included) by this laptop UTC (ms), if that
    /// is before max_block_minutes. It only shortens a session: the campaign
    /// resumes by run id, so what is measured does not change.
    pub stop_by_laptop_ms: Option<i64>,
    pub lock_wait: Duration,
    /// Pilot-only switches for short functional checks.
    pub no_benchmode: bool,
    pub skip_ceilings: bool,
    pub max_runs: Option<usize>,
    pub env_snapshot: Option<PathBuf>,
}

pub fn home() -> String {
    std::env::var("HOME").unwrap_or_else(|_| "/root".into())
}

#[derive(Clone, Copy)]
pub struct Clock {
    pub offset_ms: Option<i64>,
}

impl Clock {
    pub fn laptop(&self, pi_ms: i64) -> Option<i64> {
        self.offset_ms.map(|o| pi_ms + o)
    }

    pub fn stamp(&self) -> Value {
        let pi = timefmt::now_unix_ms();
        json!({
            "pi_unix_ms": pi,
            "pi_iso": timefmt::iso_utc_ms(pi),
            "laptop_utc_est": self.laptop(pi).map(timefmt::iso_utc_ms),
        })
    }
}

/// Append to `~/kdb-side-project.log` (every sudo / system change).
pub fn kdb_log(clock: &Clock, msg: &str) {
    let pi = timefmt::now_unix_ms();
    let laptop = clock
        .laptop(pi)
        .map_or_else(|| "unknown".to_string(), timefmt::iso_utc_ms);
    let line = format!(
        "{} pi-infer M1: {msg} (laptop UTC ~{laptop})\n",
        timefmt::iso_utc_ms(pi)
    );
    let path = Path::new(&home()).join("kdb-side-project.log");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

fn benchmode(arg: &str) -> (bool, String) {
    match Command::new("sudo")
        .args(["-n", "/usr/local/sbin/pinfer-benchmode", arg])
        .output()
    {
        Ok(o) => (
            o.status.success(),
            format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            )
            .trim()
            .to_string(),
        ),
        Err(e) => (false, e.to_string()),
    }
}

/// Turns benchmode off on drop once `on` was attempted.
struct BenchMode {
    clock: Clock,
    on: bool,
    label: String,
}

impl Drop for BenchMode {
    fn drop(&mut self) {
        if self.on {
            let (ok, out) = benchmode("off");
            kdb_log(
                &self.clock,
                &format!("sudo pinfer-benchmode off ({}) ok={ok}", self.label),
            );
            eprintln!("benchmode off: ok={ok} {out}");
        }
    }
}

pub fn sha256_file(p: &Path) -> io::Result<String> {
    let o = Command::new("sha256sum").arg(p).output()?;
    if !o.status.success() {
        return Err(io::Error::other(format!(
            "sha256sum {}: {}",
            p.display(),
            String::from_utf8_lossy(&o.stderr).trim()
        )));
    }
    String::from_utf8_lossy(&o.stdout)
        .split_whitespace()
        .next()
        .map(str::to_string)
        .ok_or_else(|| io::Error::other("sha256sum printed nothing"))
}

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(p).ok()?).ok()
}

fn write_json_atomic(p: &Path, v: &Value) -> io::Result<()> {
    let tmp = p.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(v)?)?;
    fs::rename(tmp, p)
}

/// Append one record. A last line cut short by a power loss is closed first, so
/// that it spoils only itself and not this record.
pub fn append_jsonl(p: &Path, v: &Value) -> io::Result<()> {
    let mut f = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(p)?;
    let mut line = Vec::new();
    if f.metadata()?.len() > 0 {
        let mut last = [0u8];
        f.seek(SeekFrom::End(-1))?;
        f.read_exact(&mut last)?;
        if last[0] != b'\n' {
            line.push(b'\n');
        }
    }
    serde_json::to_writer(&mut line, v)?;
    line.push(b'\n');
    f.write_all(&line)?;
    f.sync_data()
}

/// What `runs.jsonl` already holds (resume).
#[derive(Default)]
pub struct Done {
    pub valid: HashSet<String>,
    pub attempts: HashMap<String, u32>,
}

pub fn load_done(runs: &Path) -> Done {
    let mut d = Done::default();
    let Ok(f) = fs::File::open(runs) else {
        return d;
    };
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if v["warmup"].as_bool() == Some(true) {
            continue;
        }
        let Some(id) = v["run_id"].as_str() else {
            continue;
        };
        // A run we killed ourselves (signal) does not use up an attempt.
        if v["measure"]["stopped"].as_bool() != Some(true) {
            *d.attempts.entry(id.to_string()).or_default() += 1;
        }
        if v["verdict"]["valid"].as_bool() == Some(true) {
            d.valid.insert(id.to_string());
        }
    }
    d
}

fn stopping() -> bool {
    STOP.load(Ordering::SeqCst)
}

fn sleep_unless_stopped(d: Duration) {
    let t0 = Instant::now();
    while t0.elapsed() < d && !stopping() {
        std::thread::sleep(Duration::from_millis(200).min(d.saturating_sub(t0.elapsed())));
    }
}

/// Wait until the SoC is at or below the start temperature (or the cap).
fn cool_down(sensors: &Sensors, g: &Gates) -> (Option<f64>, f64) {
    let t0 = Instant::now();
    loop {
        let t = sensors.temp_c();
        let cool = t.is_none_or(|c| c <= g.start_temp_c);
        if cool || t0.elapsed().as_secs() >= g.cooldown_cap_s || stopping() {
            return (t, t0.elapsed().as_secs_f64());
        }
        sleep_unless_stopped(Duration::from_secs(1));
    }
}

/// Gate 6: wait until no other process is busy (or the cap).
fn wait_quiet(g: &Gates) -> (procfs::BusyReport, f64) {
    let me = std::process::id() as i32;
    let t0 = Instant::now();
    loop {
        let r = procfs::busy_check(
            Duration::from_secs_f64(g.busy_window_s),
            &[me],
            g.max_proc_pct,
        );
        let ok = r.busy_cpus <= g.max_busy_cpus && r.procs.is_empty();
        if ok || t0.elapsed().as_secs() >= g.busy_wait_cap_s || stopping() {
            return (r, t0.elapsed().as_secs_f64());
        }
        sleep_unless_stopped(Duration::from_secs(3));
    }
}

fn fmax(xs: &[f64]) -> Option<f64> {
    xs.iter().copied().reduce(f64::max)
}

fn fmin(xs: &[f64]) -> Option<f64> {
    xs.iter().copied().reduce(f64::min)
}

pub fn thermal_summary(s: &[Sample]) -> Value {
    let temps: Vec<f64> = s
        .iter()
        .filter_map(|x| x.temp_mc)
        .map(|m| m as f64 / 1000.0)
        .collect();
    let arm: Vec<f64> = s
        .iter()
        .filter_map(|x| x.arm_hz)
        .map(|h| h as f64 / 1e9)
        .collect();
    let thr = s
        .iter()
        .filter_map(|x| x.throttled)
        .fold(0u32, |a, b| a | b);
    json!({
        "n": s.len(),
        "temp_c_max": fmax(&temps),
        "temp_c_median": (!temps.is_empty()).then(|| crate::stats::median(&temps)),
        "arm_ghz_min": fmin(&arm),
        "fan_state_min": s.iter().filter_map(|x| x.fan_state).min(),
        "fan_rpm_min": s.iter().filter_map(|x| x.fan_rpm).min(),
        "volt_lcrit_alarm_max": s.iter().filter_map(|x| x.volt_lcrit_alarm).max(),
        "throttled_or": format!("0x{thr:x}"),
    })
}

fn hex(v: Option<u32>) -> Option<String> {
    v.map(|t| format!("0x{t:x}"))
}

fn all_cpus() -> Vec<usize> {
    (0..std::thread::available_parallelism().map_or(4, |n| n.get())).collect()
}

struct Ctx<'a> {
    spec: &'a Spec,
    dir: PathBuf,
    session: String,
    logger: &'a Logger,
    sensors: &'a Sensors,
    clock: Clock,
    home: String,
    flags: Vec<String>,
}

fn labelled(logger: &Logger, t_start: f64, label: &str) -> Vec<Sample> {
    logger
        .since(t_start)
        .into_iter()
        .filter(|s| s.run_id == label)
        .collect()
}

/// One gated, measured llama-bench run; returns its `runs.jsonl` record.
fn run_one(
    ctx: &Ctx,
    slot: Option<&Slot>,
    combo: Combo,
    run_id: &str,
    attempt: u32,
) -> io::Result<Value> {
    let spec = ctx.spec;
    let engine = &spec.engines[combo.engine];
    let model = &spec.models[combo.model];
    let cpus = spec.cpuset(combo.threads);
    let model_path = expand_home(&model.file, &ctx.home);
    let mut argv = vec![expand_home(&engine.bin, &ctx.home)];
    argv.extend(spec.llama_args(engine, &model_path, combo.threads));

    ctx.logger.set_run("-");
    let (start_temp, wait_s) = cool_down(ctx.sensors, &spec.gates);
    let (busy, busy_wait_s) = wait_quiet(&spec.gates);
    let canary_pre = canary::on_cpus(&cpus, 5, 4000);
    let thr_pre = ctx.sensors.throttled();

    let stem = format!("{run_id}-a{attempt}");
    let out_rel = format!("logs/{stem}.out");
    let err_rel = format!("logs/{stem}.err");
    let opts = Options {
        argv,
        env: measure::env_with(&engine.env),
        cpus: Some(cpus.clone()),
        stdout: Some(ctx.dir.join(&out_rel)),
        stderr: Some(ctx.dir.join(&err_rel)),
        events: perf::default_events(),
        rss_interval: Duration::from_millis(50),
        timeout: Some(Duration::from_secs(spec.campaign.run_timeout_s)),
    };
    let t_start = ctx.logger.base.elapsed().as_secs_f64();
    let pi_start = timefmt::now_unix_ms();
    ctx.logger.set_run(run_id);
    let outcome = measure::run(&opts);
    ctx.logger.set_run("-");
    let thr_post = ctx.sensors.throttled();
    let canary_post = canary::on_cpus(&cpus, 5, 4000);
    let samples = labelled(ctx.logger, t_start, run_id);

    let stdout = fs::read_to_string(ctx.dir.join(&out_rel)).unwrap_or_default();
    let results = llama::parse_jsonl(&stdout);
    let tests_ok = llama::has_all(&results, &spec.tests());
    let (measure_v, exit_ok, multiplexed) = match &outcome {
        Ok(o) => (
            serde_json::to_value(o)?,
            o.ok(),
            o.pmu.values().any(|p| p.multiplexed),
        ),
        Err(e) => (json!({ "error": e.to_string() }), false, false),
    };
    let ev = Evidence {
        throttled_pre: thr_pre,
        throttled_post: thr_post,
        samples: samples.iter().map(Sample::gate).collect(),
        start_temp_c: start_temp,
        canary_pre_ghz: canary::min_ghz(&canary_pre),
        canary_post_ghz: canary::min_ghz(&canary_post),
        busy_cpus: busy.busy_cpus.is_finite().then_some(busy.busy_cpus),
        busy_procs: busy.procs.iter().map(|(_, c, p)| (c.clone(), *p)).collect(),
        exit_ok,
        tests_ok,
    };
    let mut verdict = gates::evaluate(&spec.gates, &ev);
    verdict.flags.extend(ctx.flags.iter().cloned());
    if multiplexed {
        verdict.flags.push("pmu-multiplexed".into());
    }
    Ok(json!({
        "run_id": run_id,
        "round": slot.map(|s| s.round),
        "index": slot.map(|s| s.index),
        "attempt": attempt,
        "warmup": slot.is_none(),
        "campaign": spec.campaign.name,
        "kind": spec.campaign.kind,
        "session": ctx.session,
        "engine": engine.name,
        "build": engine.build,
        "pinning": engine.pinning,
        "model": model.name,
        "quant": model.quant,
        "threads": combo.threads,
        "cpus": cpus,
        "env_overrides": engine.env,
        "start": {
            "pi_unix_ms": pi_start,
            "laptop_utc_ms_est": ctx.clock.laptop(pi_start),
        },
        "pre": {
            "cooldown_wait_s": wait_s,
            "start_temp_c": start_temp,
            "busy": busy,
            "busy_wait_s": busy_wait_s,
            "canary_ghz": canary_pre,
            "throttled": hex(thr_pre),
        },
        "post": {
            "canary_ghz": canary_post,
            "throttled": hex(thr_post),
        },
        "thermal": thermal_summary(&samples),
        "measure": measure_v,
        "results": results,
        "logs": { "stdout": out_rel, "stderr": err_rel },
        "verdict": verdict,
    }))
}

/// membw + peakops, each after a cool-down, labelled in the thermal log.
fn run_ceilings(ctx: &Ctx, phase: &str) -> Value {
    let Some(c) = &ctx.spec.ceilings else {
        return Value::Null;
    };
    let mut out = Vec::new();
    for (tool, bin, args) in [
        ("membw", &c.membw_bin, &c.membw_args),
        ("peakops", &c.peakops_bin, &c.peakops_args),
    ] {
        if stopping() {
            break;
        }
        ctx.logger.set_run("-");
        let (start_temp, wait_s) = cool_down(ctx.sensors, &ctx.spec.gates);
        let label = format!("{}-{phase}-{tool}", ctx.session);
        let rel = format!("ceilings/{label}.jsonl");
        let mut argv = vec![expand_home(bin, &ctx.home)];
        argv.extend(args.iter().cloned());
        let opts = Options {
            argv,
            env: measure::env_with(&BTreeMap::new()),
            // The runner is pinned to CPU0 and fork copies that: widen it.
            cpus: Some(all_cpus()),
            stdout: Some(ctx.dir.join(&rel)),
            stderr: Some(ctx.dir.join(format!("ceilings/{label}.err"))),
            events: vec![],
            rss_interval: Duration::from_secs(1),
            timeout: Some(Duration::from_secs(1800)),
        };
        let t_start = ctx.logger.base.elapsed().as_secs_f64();
        let thr_pre = ctx.sensors.throttled();
        ctx.logger.set_run(&label);
        let r = measure::run(&opts);
        ctx.logger.set_run("-");
        let samples = labelled(ctx.logger, t_start, &label);
        out.push(json!({
            "tool": tool,
            "phase": phase,
            "file": rel,
            "cooldown_wait_s": wait_s,
            "start_temp_c": start_temp,
            "throttled_pre": hex(thr_pre),
            "throttled_post": hex(ctx.sensors.throttled()),
            "thermal": thermal_summary(&samples),
            "measure": match r {
                Ok(o) => serde_json::to_value(o).unwrap_or(Value::Null),
                Err(e) => json!({ "error": e.to_string() }),
            },
        }));
    }
    Value::Array(out)
}

/// Run one session of the campaign. Returns a one-line summary.
pub fn run_campaign(a: &RunArgs) -> Result<String, String> {
    measure::install_stop_handler();
    let pi_launch = timefmt::now_unix_ms();
    let clock = Clock {
        offset_ms: a.laptop_utc_ms.map(|l| l - pi_launch),
    };
    let text =
        fs::read_to_string(&a.spec_path).map_err(|e| format!("{}: {e}", a.spec_path.display()))?;
    let spec = Spec::parse(&text)?;
    let c = &spec.campaign;
    let kernel = procfs::kernel_release();
    let pilot = c.kind == "pilot";
    if !pilot {
        if a.spec_dirty || a.spec_git.is_none() {
            return Err(format!(
                "refusing: a {} campaign needs a committed, unmodified spec",
                c.kind
            ));
        }
        if a.no_benchmode || a.skip_ceilings || a.max_runs.is_some() {
            return Err(
                "refusing: --no-benchmode/--skip-ceilings/--max-runs are for pilots".into(),
            );
        }
    }
    if let Some(k) = &c.expect_kernel
        && *k != kernel
        && !pilot
    {
        return Err(format!(
            "refusing: kernel {kernel} is not expect_kernel {k}"
        ));
    }

    let home = home();
    let dir = a.out_root.join(&c.name);
    for sub in ["logs", "thermal", "ceilings", "env"] {
        fs::create_dir_all(dir.join(sub)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let man_path = dir.join("manifest.json");
    let runs_path = dir.join("runs.jsonl");
    if a.stop_by_laptop_ms.is_some() && clock.offset_ms.is_none() {
        return Err("--stop-by needs --laptop-utc".into());
    }
    let mut manifest = read_json(&man_path).unwrap_or_else(|| {
        json!({
            "campaign": c.name,
            "kind": c.kind,
            "spec_text": text,
            "spec_git": a.spec_git,
            "spec_blob_sha256": a.spec_blob_sha256,
            "spec_dirty": a.spec_dirty,
            "created": clock.stamp(),
            "sessions": [],
        })
    });
    if manifest["spec_text"].as_str() != Some(text.as_str()) {
        return Err("refusing: this spec differs from the one the campaign started with; use a new campaign name".into());
    }
    let session = format!(
        "s{:02}",
        manifest["sessions"].as_array().map_or(0, Vec::len) + 1
    );

    if let Some(nb) = a.not_before_laptop_ms {
        let off = clock.offset_ms.ok_or("--not-before needs --laptop-utc")?;
        let target = nb - off;
        eprintln!(
            "waiting until laptop UTC {} (Pi clock {})",
            timefmt::iso_utc_ms(nb),
            timefmt::iso_utc_ms(target)
        );
        while timefmt::now_unix_ms() < target {
            if stopping() {
                return Err("stopped while waiting for --not-before".into());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    // The runner and the logger live on CPU0 (PLAN §3.5).
    let _ = cpus::pin_current_thread(&[0]);

    let largest = spec.models.iter().map(|m| m.size).max().unwrap_or(0);
    let avail = procfs::meminfo_kb("MemAvailable").unwrap_or(0) * 1024;
    if avail < 2 * largest {
        return Err(format!(
            "MemAvailable {avail} B < 2x the largest model ({largest} B)"
        ));
    }
    for e in &spec.engines {
        let b = expand_home(&e.bin, &home);
        if !Path::new(&b).is_file() {
            return Err(format!("engine {}: {b} not found", e.name));
        }
    }

    // Never wait past the point where a session is no longer worth starting, and
    // look again once the lock is ours: it may have come late.
    let left = || Some((a.stop_by_laptop_ms? - clock.laptop(timefmt::now_unix_ms())?) as f64 / 1e3);
    let wait = lock_wait(a.lock_wait, left())?;
    let lock = lock::acquire_wait(&format!("campaign:{}:{session}", c.name), wait)
        .map_err(|e| e.to_string())?;
    eprintln!("lock: {}", lock.line());
    lock_wait(Duration::ZERO, left())?;

    // The binaries of a campaign must not change between its sessions.
    let mut engine_files = BTreeMap::new();
    for e in &spec.engines {
        engine_files.insert(
            e.name.clone(),
            engine_hashes(Path::new(&expand_home(&e.bin, &home))).map_err(|e| e.to_string())?,
        );
    }
    let engine_files = json!(engine_files);
    if manifest["sessions"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|s| s["engine_files"].is_object() && s["engine_files"] != engine_files)
    {
        return Err("refusing: an engine binary differs from an earlier session's".into());
    }

    // Model integrity, under the lock (it reads every model once).
    let mut model_check = BTreeMap::new();
    for m in &spec.models {
        let p = expand_home(&m.file, &home);
        let len = fs::metadata(&p).map_err(|e| format!("{p}: {e}"))?.len();
        if len != m.size {
            return Err(format!("{p}: size {len}, spec says {}", m.size));
        }
        let h = sha256_file(Path::new(&p)).map_err(|e| e.to_string())?;
        if h != m.sha256 {
            return Err(format!("{p}: sha256 {h} does not match the spec"));
        }
        model_check.insert(m.name.clone(), "sha256+size ok");
    }

    let mut flags = Vec::new();
    let mut bm = BenchMode {
        clock,
        on: false,
        label: format!("{} {session}", c.name),
    };
    let benchmode_v = if a.no_benchmode {
        flags.push("no-benchmode".to_string());
        Value::Null
    } else {
        // Set first: a half-applied `on` still needs its `off`.
        bm.on = true;
        let (ok, out) = benchmode("on");
        kdb_log(
            &clock,
            &format!("sudo pinfer-benchmode on ({}) ok={ok}", bm.label),
        );
        if !ok {
            return Err(format!("pinfer-benchmode on failed: {out}"));
        }
        let (_, status) = benchmode("status");
        json!({ "on": out, "status": status })
    };
    if pilot && c.expect_kernel.as_deref().is_some_and(|k| k != kernel) {
        flags.push("kernel-mismatch".into());
    }
    if pilot {
        flags.push("pilot".into());
    }

    let snap_path = a
        .env_snapshot
        .clone()
        .unwrap_or_else(|| Path::new(&home).join("pi-infer/bin/env-snapshot"));
    let snap = Command::new(&snap_path).output().map_or_else(
        |e| format!("env-snapshot {} failed: {e}", snap_path.display()),
        |o| String::from_utf8_lossy(&o.stdout).into_owned(),
    );
    let _ = fs::write(dir.join("env").join(format!("{session}.txt")), &snap);

    let sensors = Sensors::discover();
    let firmware_check = json!({
        "source": sensors.firmware_source(),
        "throttled": hex(sensors.throttled()),
        "vcgencmd_throttled": hex(thermal::vcgencmd_throttled()),
        "arm_hz": sensors.arm_hz(),
        "vcgencmd_arm_hz": thermal::vcgencmd_arm_hz(),
    });
    let thermal_rel = format!("thermal/{session}.csv");
    let logger = Logger::start(
        Sensors::discover(),
        &dir.join(&thermal_rel),
        Duration::from_secs(1),
        Some(0),
    )
    .map_err(|e| format!("thermal logger: {e}"))?;

    let sessions = manifest["sessions"]
        .as_array_mut()
        .ok_or("manifest: sessions")?;
    sessions.push(json!({
        "session": session,
        "start": clock.stamp(),
        "clock": {
            "laptop_utc_ms_at_launch": a.laptop_utc_ms,
            "pi_unix_ms_at_launch": pi_launch,
            "offset_ms": clock.offset_ms,
        },
        "kernel": kernel,
        "kernel_version": procfs::kernel_version(),
        "boot_id": procfs::boot_id(),
        "hostname": procfs::hostname(),
        "runner_pid": std::process::id(),
        "lock": lock.line(),
        "spec_git": a.spec_git,
        "spec_blob_sha256": a.spec_blob_sha256,
        "spec_dirty": a.spec_dirty,
        "switches": {
            "no_benchmode": a.no_benchmode,
            "skip_ceilings": a.skip_ceilings,
            "max_runs": a.max_runs,
            "stop_by_laptop_ms": a.stop_by_laptop_ms,
        },
        "models": model_check,
        "engine_files": engine_files,
        "benchmode": benchmode_v,
        "firmware": firmware_check,
        "env_snapshot_file": format!("env/{session}.txt"),
        "thermal_file": thermal_rel,
        "flags": flags,
        "status": "running",
    }));
    let si = sessions.len() - 1;
    write_json_atomic(&man_path, &manifest).map_err(|e| e.to_string())?;

    let ctx = Ctx {
        spec: &spec,
        dir: dir.clone(),
        session: session.clone(),
        logger: &logger,
        sensors: &sensors,
        clock,
        home,
        flags,
    };
    let t_session = Instant::now();
    let mut counts = (0usize, 0usize); // (valid, invalid) this session
    let body = session_body(
        a,
        &ctx,
        &runs_path,
        t_session,
        &mut manifest,
        si,
        &man_path,
        &mut counts,
    );

    let (status, reason) = match &body {
        Ok(r) => ("ended", r.clone()),
        Err(e) => ("error", e.clone()),
    };
    let done = load_done(&runs_path);
    let slots = schedule::schedule(&spec);
    let exhausted = slots.iter().all(|s| {
        done.valid.contains(&s.run_id)
            || done.attempts.get(&s.run_id).copied().unwrap_or(0) >= c.max_attempts
    });
    let s = &mut manifest["sessions"][si];
    s["status"] = json!(status);
    s["stop_reason"] = json!(reason);
    s["end"] = clock.stamp();
    s["elapsed_s"] = json!(t_session.elapsed().as_secs_f64());
    s["runs_valid"] = json!(counts.0);
    s["runs_invalid"] = json!(counts.1);
    manifest["valid_runs"] = json!(
        slots
            .iter()
            .filter(|s| done.valid.contains(&s.run_id))
            .count()
    );
    manifest["planned_runs"] = json!(slots.len());
    manifest["complete"] = json!(exhausted);
    let _ = write_json_atomic(&man_path, &manifest);
    logger.stop();
    drop(bm);
    drop(lock);
    let summary = format!(
        "{} {session}: {status} ({reason}); this session {} valid / {} invalid; campaign {}/{} valid{}",
        c.name,
        counts.0,
        counts.1,
        manifest["valid_runs"],
        slots.len(),
        if exhausted { ", complete" } else { "" }
    );
    match body {
        Ok(_) => Ok(summary),
        Err(_) => Err(summary),
    }
}

/// A session with less time than this before `--stop-by` is not started: model
/// hashes, two ceiling passes and the warm-up alone take about ten minutes.
const MIN_SESSION_S: f64 = 900.0;

/// How long to wait for the lock, given the time left to `--stop-by`; an error
/// when too little is left for a session at all.
fn lock_wait(asked: Duration, left_s: Option<f64>) -> Result<Duration, String> {
    match left_s {
        Some(s) if s < MIN_SESSION_S => Err(format!(
            "refusing: {s:.0} s left before --stop-by, a session needs {MIN_SESSION_S:.0} s"
        )),
        Some(s) => Ok(asked.min(Duration::from_secs_f64(s - MIN_SESSION_S))),
        None => Ok(asked),
    }
}

/// sha256 of an engine binary, of the binary a `<name>-bench` wrapper runs, and
/// of the shared libraries beside it, by file name.
fn engine_hashes(bin: &Path) -> io::Result<BTreeMap<String, String>> {
    let mut files = vec![bin.to_path_buf()];
    let name = |p: &Path| {
        p.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    if let Some(inner) = name(bin).strip_suffix("-bench") {
        let inner = bin.with_file_name(inner);
        if inner.is_file() {
            files.push(inner);
        }
    }
    if let Some(dir) = bin.parent() {
        for e in fs::read_dir(dir)? {
            let p = e?.path();
            if p.is_file() && name(&p).contains(".so") {
                files.push(p);
            }
        }
    }
    files
        .iter()
        .map(|p| Ok((name(p), sha256_file(p)?)))
        .collect()
}

/// Session length limit in seconds and the stop reason it gives: the spec's
/// block cap, or the time left to `--stop-by` when that is shorter.
fn session_cap(max_block_minutes: u64, left_s: Option<f64>) -> (f64, &'static str) {
    let block = (max_block_minutes * 60) as f64;
    match left_s {
        Some(s) if s < block => (s.max(0.0), "stop_by"),
        _ => (block, "block_cap"),
    }
}

#[allow(clippy::too_many_arguments)]
fn session_body(
    a: &RunArgs,
    ctx: &Ctx,
    runs_path: &Path,
    t_session: Instant,
    manifest: &mut Value,
    si: usize,
    man_path: &Path,
    counts: &mut (usize, usize),
) -> Result<String, String> {
    let spec = ctx.spec;
    let c = &spec.campaign;
    let io = |e: io::Error| e.to_string();

    // Fixed before the start ceilings, on the same clock as t_session.
    let left_s = a
        .stop_by_laptop_ms
        .and_then(|s| Some((s - ctx.clock.laptop(timefmt::now_unix_ms())?) as f64 / 1e3))
        .map(|s| s + t_session.elapsed().as_secs_f64());
    let (cap_s, cap_reason) = session_cap(c.max_block_minutes, left_s);

    let mut reserve_s = 0.0;
    if !a.skip_ceilings && spec.ceilings.is_some() {
        let t0 = Instant::now();
        manifest["sessions"][si]["ceilings_start"] = run_ceilings(ctx, "start");
        reserve_s = t0.elapsed().as_secs_f64();
        write_json_atomic(man_path, manifest).map_err(io)?;
    }

    let slots = schedule::schedule(spec);
    let mut done = load_done(runs_path);
    let pending = |done: &Done, s: &Slot| {
        !done.valid.contains(&s.run_id)
            && done.attempts.get(&s.run_id).copied().unwrap_or(0) < c.max_attempts
    };

    // Until a combo has run, assume the slowest seen so far, warm-ups included.
    let mut slowest = 0f64;
    // Session warm-up: full runs of the first pending combo, discarded.
    if let Some(first) = slots.iter().find(|s| pending(&done, s)) {
        for k in 1..=c.session_warmups {
            if stopping() {
                break;
            }
            let id = format!("{}-warmup{k}", ctx.session);
            let t0 = Instant::now();
            let rec = run_one(ctx, None, first.combo, &id, 1).map_err(io)?;
            slowest = slowest.max(t0.elapsed().as_secs_f64());
            append_jsonl(runs_path, &rec).map_err(io)?;
        }
    }

    let mut est: HashMap<Combo, f64> = HashMap::new();
    let mut runs = 0usize;
    // block_cap, stop_by and max_runs still run the end ceilings (reserve_s keeps time
    // for them); only a signal skips them.
    let mut reason = "complete";
    'rounds: for r in 1..=c.n {
        loop {
            let todo: Vec<&Slot> = slots
                .iter()
                .filter(|s| s.round == r && pending(&done, s))
                .collect();
            if todo.is_empty() {
                break;
            }
            for s in todo {
                if stopping() {
                    return Ok("signal".into());
                }
                if a.max_runs.is_some_and(|m| runs >= m) {
                    reason = "max_runs";
                    break 'rounds;
                }
                // A sticky throttle bit hides the next event from gate 2, so a
                // result campaign does not go on under one.
                if c.kind == "results"
                    && ctx.sensors.throttled().unwrap_or(0) & gates::STICKY_BITS != 0
                {
                    reason = "sticky_throttle";
                    break 'rounds;
                }
                let guess = est.get(&s.combo).copied().unwrap_or(slowest);
                if t_session.elapsed().as_secs_f64() + guess + reserve_s > cap_s {
                    reason = cap_reason;
                    break 'rounds;
                }
                let attempt = done.attempts.get(&s.run_id).copied().unwrap_or(0) + 1;
                let t0 = Instant::now();
                let rec = run_one(ctx, Some(s), s.combo, &s.run_id, attempt).map_err(io)?;
                append_jsonl(runs_path, &rec).map_err(io)?;
                let took = t0.elapsed().as_secs_f64();
                est.insert(s.combo, took);
                slowest = slowest.max(took);
                runs += 1;
                let valid = rec["verdict"]["valid"].as_bool() == Some(true);
                if rec["measure"]["stopped"].as_bool() != Some(true) {
                    *done.attempts.entry(s.run_id.clone()).or_default() += 1;
                }
                if valid {
                    done.valid.insert(s.run_id.clone());
                    counts.0 += 1;
                } else {
                    counts.1 += 1;
                }
                eprintln!(
                    "{} a{attempt}: {} {}",
                    s.run_id,
                    if valid { "valid" } else { "INVALID" },
                    rec["verdict"]["reasons"]
                );
            }
        }
    }

    if !a.skip_ceilings && spec.ceilings.is_some() && !stopping() {
        manifest["sessions"][si]["ceilings_end"] = run_ceilings(ctx, "end");
    }
    Ok(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_by_only_shortens_a_session() {
        assert_eq!(session_cap(170, None), (10_200.0, "block_cap"));
        assert_eq!(session_cap(170, Some(99_999.0)), (10_200.0, "block_cap"));
        assert_eq!(session_cap(170, Some(3_600.0)), (3_600.0, "stop_by"));
        assert_eq!(session_cap(170, Some(-5.0)), (0.0, "stop_by"));
    }

    #[test]
    fn no_session_starts_too_close_to_the_stop_time() {
        let m = Duration::from_secs(1800);
        assert_eq!(lock_wait(m, None), Ok(m));
        assert_eq!(lock_wait(m, Some(10_000.0)), Ok(m));
        assert_eq!(lock_wait(m, Some(1000.0)), Ok(Duration::from_secs(100)));
        assert!(lock_wait(m, Some(899.0)).is_err());
        assert!(lock_wait(Duration::ZERO, Some(-5.0)).is_err());
    }

    #[test]
    fn engine_hashes_cover_the_wrapped_binary_and_libraries() {
        let dir = std::env::temp_dir().join(format!("pinfer-eng-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for f in ["x-bench", "x", "libggml.so", "notes"] {
            fs::write(dir.join(f), f).unwrap();
        }
        let h = engine_hashes(&dir.join("x-bench")).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(h.keys().collect::<Vec<_>>(), ["libggml.so", "x", "x-bench"]);
    }

    #[test]
    fn a_torn_line_spoils_only_itself() {
        let p = std::env::temp_dir().join(format!("pinfer-torn-{}.jsonl", std::process::id()));
        let rec = |id: &str| json!({"run_id": id, "verdict": {"valid": true}});
        fs::write(&p, format!("{}\n{{\"run_id\": \"b\", \"verd", rec("a"))).unwrap();
        append_jsonl(&p, &rec("c")).unwrap();
        append_jsonl(&p, &rec("d")).unwrap();
        let d = load_done(&p);
        fs::remove_file(&p).unwrap();
        let mut ids: Vec<_> = d.valid.into_iter().collect();
        ids.sort();
        assert_eq!(ids, ["a", "c", "d"]);
    }

    #[test]
    fn resume_counts_attempts() {
        let dir = std::env::temp_dir().join(format!("pinfer-campaign-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("runs.jsonl");
        let _ = fs::remove_file(&p);
        for v in [
            json!({"run_id": "a", "verdict": {"valid": false}, "measure": {"stopped": false}}),
            json!({"run_id": "a", "verdict": {"valid": true}, "measure": {"stopped": false}}),
            json!({"run_id": "b", "verdict": {"valid": false}, "measure": {"stopped": true}}),
            json!({"run_id": "s01-warmup1", "warmup": true, "verdict": {"valid": true}}),
        ] {
            append_jsonl(&p, &v).unwrap();
        }
        let d = load_done(&p);
        assert_eq!(d.attempts.get("a"), Some(&2));
        assert_eq!(d.attempts.get("b"), None);
        assert!(d.valid.contains("a") && !d.valid.contains("s01-warmup1"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
