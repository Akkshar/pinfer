//! Validity gates (PLAN.md §4.3). A run that fails any gate is INVALID and
//! re-queued. The gates are a pure function of the evidence the runner
//! collects, so they are unit-tested with synthetic logs.
//!
//! Two deliberate changes from the plan's wording (recorded in PLAN.md §4.3):
//! - Gate 6 uses CPU busy time over a short window (`/proc/stat`) and a
//!   per-process scan instead of the 1-minute loadavg, which still contains
//!   the previous run of the same campaign.
//! - An extra gate checks every 1 Hz firmware `measure_clock arm` sample.

use serde::{Deserialize, Serialize};

/// Gate thresholds; the defaults are the plan's values.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Gates {
    /// Gate 3: invalid if any sample reaches this temperature (°C).
    pub max_temp_c: f64,
    /// Gate 4: the runner waits until the SoC is at or below this (°C) ...
    pub start_temp_c: f64,
    /// ... for at most this long, then starts anyway and marks the run invalid.
    pub cooldown_cap_s: u64,
    /// Gate 5: invalid if the canary before or after is below this (GHz).
    pub canary_min_ghz: f64,
    /// Extra gate: invalid if a firmware clock sample is below this (GHz); 0 disables.
    pub min_sample_clock_ghz: f64,
    /// Gate 6: max CPUs' worth of busy time over the window before a run.
    pub max_busy_cpus: f64,
    /// Gate 6: max CPU % (of one CPU) for any process other than the runner.
    pub max_proc_pct: f64,
    /// Gate 6: the measurement window (s).
    pub busy_window_s: f64,
    /// Gate 6: how long to keep re-checking a busy system before giving up (s).
    pub busy_wait_cap_s: u64,
}

impl Default for Gates {
    fn default() -> Self {
        Gates {
            max_temp_c: 75.0,
            start_temp_c: 55.0,
            cooldown_cap_s: 600,
            canary_min_ghz: 2.35,
            min_sample_clock_ghz: 2.35,
            max_busy_cpus: 0.5,
            max_proc_pct: 5.0,
            busy_window_s: 2.0,
            busy_wait_cap_s: 60,
        }
    }
}

/// One thermal-logger sample, as the gates see it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GateSample {
    pub temp_c: Option<f64>,
    /// `vcgencmd get_throttled` bits.
    pub throttled: Option<u32>,
    /// Firmware-measured ARM clock (Hz).
    pub arm_hz: Option<u64>,
}

/// Everything the gates look at for one run.
#[derive(Clone, Debug, Default)]
pub struct Evidence {
    /// get_throttled just before the run started.
    pub throttled_pre: Option<u32>,
    /// get_throttled just after it ended.
    pub throttled_post: Option<u32>,
    /// Logger samples taken while the run was going.
    pub samples: Vec<GateSample>,
    /// SoC temperature when the run started (after the cool-down wait).
    pub start_temp_c: Option<f64>,
    pub canary_pre_ghz: Option<f64>,
    pub canary_post_ghz: Option<f64>,
    /// CPUs' worth of busy time in the pre-run window.
    pub busy_cpus: Option<f64>,
    /// Other processes over the limit in the pre-run window: (name, % of a CPU).
    pub busy_procs: Vec<(String, f64)>,
    /// The engine exited with status 0.
    pub exit_ok: bool,
    /// Every expected test result was found in the engine's output.
    pub tests_ok: bool,
}

/// The gates' decision. `reasons` make a run invalid; `flags` are notes.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Verdict {
    pub valid: bool,
    pub reasons: Vec<String>,
    pub flags: Vec<String>,
}

const NOW_BITS: u32 = 0x0000_000f;
pub const STICKY_BITS: u32 = 0x000f_0000;

/// Apply every gate to the evidence of one run.
pub fn evaluate(g: &Gates, e: &Evidence) -> Verdict {
    let mut reasons = Vec::new();
    let mut flags = Vec::new();

    if !e.exit_ok {
        reasons.push("engine_exit".to_string());
    }
    if !e.tests_ok {
        reasons.push("tests_missing".to_string());
    }

    // Gates 1 and 2: get_throttled.
    let throttle_words: Vec<u32> = e
        .samples
        .iter()
        .filter_map(|s| s.throttled)
        .chain(e.throttled_post)
        .collect();
    if throttle_words.is_empty() && e.throttled_pre.is_none() {
        flags.push("throttle-unverified".to_string());
    }
    let now = throttle_words.iter().fold(0, |acc, w| acc | (w & NOW_BITS));
    if now != 0 {
        reasons.push(format!("throttled_now:0x{now:x}"));
    }
    if let Some(pre) = e.throttled_pre {
        let sticky_new = throttle_words
            .iter()
            .fold(0, |acc, w| acc | (w & STICKY_BITS & !pre));
        if sticky_new != 0 {
            reasons.push(format!("sticky_new:0x{sticky_new:x}"));
        }
        if pre & STICKY_BITS != 0 {
            flags.push(format!("sticky_preset:0x{:x}", pre & STICKY_BITS));
        }
    }

    // Gate 3: temperature ceiling during the run.
    let temps: Vec<f64> = e.samples.iter().filter_map(|s| s.temp_c).collect();
    if temps.is_empty() {
        flags.push("no-temp-samples".to_string());
    }
    if let Some(t) = temps.iter().copied().reduce(f64::max)
        && t >= g.max_temp_c
    {
        reasons.push(format!("temp_max:{t:.1}"));
    }

    // Gate 4: start temperature.
    match e.start_temp_c {
        Some(t) if t > g.start_temp_c => reasons.push(format!("start_temp:{t:.1}")),
        None => flags.push("no-start-temp".to_string()),
        _ => {}
    }

    // Gate 5: the canary.
    for (label, v) in [
        ("canary_pre", e.canary_pre_ghz),
        ("canary_post", e.canary_post_ghz),
    ] {
        match v {
            Some(ghz) if ghz < g.canary_min_ghz => reasons.push(format!("{label}:{ghz:.3}")),
            None => flags.push(format!("no-{label}")),
            _ => {}
        }
    }

    // Extra gate: firmware clock samples.
    if g.min_sample_clock_ghz > 0.0
        && let Some(hz) = e.samples.iter().filter_map(|s| s.arm_hz).min()
    {
        let ghz = hz as f64 / 1e9;
        if ghz < g.min_sample_clock_ghz {
            reasons.push(format!("clock_dip:{ghz:.3}"));
        }
    }

    // Gate 6: a quiet system at the start.
    if let Some(b) = e.busy_cpus
        && b > g.max_busy_cpus
    {
        reasons.push(format!("busy_cpus:{b:.2}"));
    }
    for (name, pct) in &e.busy_procs {
        if *pct > g.max_proc_pct {
            reasons.push(format!("busy_proc:{name}={pct:.1}%"));
        }
    }

    Verdict {
        valid: reasons.is_empty(),
        reasons,
        flags,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(t: f64, thr: u32, hz: u64) -> GateSample {
        GateSample {
            temp_c: Some(t),
            throttled: Some(thr),
            arm_hz: Some(hz),
        }
    }

    fn clean() -> Evidence {
        Evidence {
            throttled_pre: Some(0),
            throttled_post: Some(0),
            samples: vec![
                sample(50.0, 0, 2_400_000_000),
                sample(58.0, 0, 2_400_000_000),
            ],
            start_temp_c: Some(48.0),
            canary_pre_ghz: Some(2.399),
            canary_post_ghz: Some(2.398),
            busy_cpus: Some(0.05),
            busy_procs: vec![],
            exit_ok: true,
            tests_ok: true,
        }
    }

    #[test]
    fn clean_run_is_valid() {
        let v = evaluate(&Gates::default(), &clean());
        assert!(v.valid, "{v:?}");
        assert!(v.flags.is_empty(), "{v:?}");
    }

    #[test]
    fn each_gate_trips() {
        let g = Gates::default();
        let check = |e: Evidence, want: &str| {
            let v = evaluate(&g, &e);
            assert!(!v.valid, "{want}: {v:?}");
            assert!(
                v.reasons.iter().any(|r| r.starts_with(want)),
                "{want}: {v:?}"
            );
        };
        // Gate 1: current under-voltage bit in one sample.
        let mut e = clean();
        e.samples[1].throttled = Some(0x1);
        check(e, "throttled_now");
        // Gate 1 also looks at the post-run word.
        let mut e = clean();
        e.throttled_post = Some(0x4);
        check(e, "throttled_now");
        // Gate 2: a sticky bit appears that was clear before.
        let mut e = clean();
        e.samples[1].throttled = Some(0x40000);
        check(e, "sticky_new");
        // Gate 3.
        let mut e = clean();
        e.samples[0].temp_c = Some(75.0);
        check(e, "temp_max");
        // Gate 4.
        let mut e = clean();
        e.start_temp_c = Some(55.1);
        check(e, "start_temp");
        // Gate 5.
        let mut e = clean();
        e.canary_post_ghz = Some(2.2);
        check(e, "canary_post");
        // Extra: firmware clock dip.
        let mut e = clean();
        e.samples[0].arm_hz = Some(1_500_000_000);
        check(e, "clock_dip");
        // Gate 6.
        let mut e = clean();
        e.busy_cpus = Some(0.9);
        check(e, "busy_cpus");
        let mut e = clean();
        e.busy_procs = vec![("cc1".into(), 40.0)];
        check(e, "busy_proc");
        // Engine failures.
        let mut e = clean();
        e.exit_ok = false;
        check(e, "engine_exit");
        let mut e = clean();
        e.tests_ok = false;
        check(e, "tests_missing");
    }

    #[test]
    fn preset_sticky_bits_are_a_flag_not_a_failure() {
        let mut e = clean();
        e.throttled_pre = Some(0xe0000);
        e.throttled_post = Some(0xe0000);
        for s in &mut e.samples {
            s.throttled = Some(0xe0000);
        }
        let v = evaluate(&Gates::default(), &e);
        assert!(v.valid, "{v:?}");
        assert!(v.flags.contains(&"sticky_preset:0xe0000".to_string()));
    }

    #[test]
    fn missing_throttle_data_is_flagged() {
        let mut e = clean();
        e.throttled_pre = None;
        e.throttled_post = None;
        for s in &mut e.samples {
            s.throttled = None;
        }
        let v = evaluate(&Gates::default(), &e);
        assert!(v.valid);
        assert!(v.flags.contains(&"throttle-unverified".to_string()));
    }

    #[test]
    fn clock_gate_can_be_disabled() {
        let g = Gates {
            min_sample_clock_ghz: 0.0,
            ..Gates::default()
        };
        let mut e = clean();
        e.samples[0].arm_hz = Some(1_500_000_000);
        assert!(evaluate(&g, &e).valid);
    }
}
