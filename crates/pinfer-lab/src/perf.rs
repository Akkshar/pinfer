//! `perf_event_open` counters (PLAN.md §4.1 "PMU"), user space only, which
//! `perf_event_paranoid=2` allows for our own processes without CAP_PERFMON.
//!
//! The Cortex-A76 has 6 programmable counters plus the cycle counter, so the
//! default set is cycles + 6 raw events, each on its own fd (no group, so
//! `inherit` works). `time_running < time_enabled` means the kernel had to
//! multiplex and the value is scaled; the result records both times.

use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{FromRawFd, RawFd};

use serde::Serialize;

pub const PERF_TYPE_HARDWARE: u32 = 0;
pub const PERF_TYPE_RAW: u32 = 4;
const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;

const FORMAT_TOTAL_TIME_ENABLED: u64 = 1;
const FORMAT_TOTAL_TIME_RUNNING: u64 = 2;

const FLAG_DISABLED: u64 = 1 << 0;
const FLAG_INHERIT: u64 = 1 << 1;
const FLAG_EXCLUDE_KERNEL: u64 = 1 << 5;
const FLAG_EXCLUDE_HV: u64 = 1 << 6;
const FLAG_ENABLE_ON_EXEC: u64 = 1 << 12;

const PERF_FLAG_FD_CLOEXEC: libc::c_ulong = 8;

/// `struct perf_event_attr`, PERF_ATTR_SIZE_VER8 (136 bytes). Fields after
/// config2 are never set here and stay zero.
#[repr(C)]
#[derive(Default)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    config1: u64,
    config2: u64,
    rest: [u64; 8],
}

const _: () = assert!(std::mem::size_of::<PerfEventAttr>() == 136);

/// An event to count.
#[derive(Clone, Debug)]
pub struct EventSpec {
    pub name: String,
    pub type_: u32,
    pub config: u64,
}

impl EventSpec {
    pub fn raw(name: &str, code: u64) -> Self {
        EventSpec {
            name: name.to_string(),
            type_: PERF_TYPE_RAW,
            config: code,
        }
    }
}

/// cycles + the six A76 events used for the roofline's bytes checks.
pub fn default_events() -> Vec<EventSpec> {
    vec![
        EventSpec {
            name: "cpu_cycles".into(),
            type_: PERF_TYPE_HARDWARE,
            config: PERF_COUNT_HW_CPU_CYCLES,
        },
        EventSpec::raw("inst_retired", 0x08),
        EventSpec::raw("bus_access", 0x19),
        EventSpec::raw("l2d_cache_refill", 0x17),
        EventSpec::raw("l2d_cache_wb", 0x18),
        EventSpec::raw("l3d_cache_refill", 0x2a),
        EventSpec::raw("ll_cache_miss_rd", 0x37),
    ]
}

/// Parse "name=0x19,name2=0x2a" (raw codes) into events; "default" gives
/// [`default_events`].
pub fn parse_events(s: &str) -> Result<Vec<EventSpec>, String> {
    if s == "default" {
        return Ok(default_events());
    }
    s.split(',')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (name, code) = p
                .split_once('=')
                .ok_or(format!("event {p}: want name=0xNN"))?;
            if name == "cpu_cycles" && code == "hw" {
                return Ok(default_events().remove(0));
            }
            let code = code.trim_start_matches("0x");
            let code = u64::from_str_radix(code, 16).map_err(|_| format!("event {p}: bad code"))?;
            Ok(EventSpec::raw(name, code))
        })
        .collect()
}

/// One open counter.
pub struct Counter {
    pub name: String,
    file: File,
}

/// A counter value with its enabled/running times (ns).
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Reading {
    pub value: u64,
    pub enabled_ns: u64,
    pub running_ns: u64,
}

impl Reading {
    /// On the PMU for less than 99.9 % of the enabled time (the slack
    /// absorbs scheduling-in latency; real multiplexing gives ~(slots/events)).
    pub fn multiplexed(&self) -> bool {
        (self.running_ns as f64) < self.enabled_ns as f64 * 0.999
    }

    pub fn delta(&self, earlier: &Reading) -> Reading {
        Reading {
            value: self.value.wrapping_sub(earlier.value),
            enabled_ns: self.enabled_ns.wrapping_sub(earlier.enabled_ns),
            running_ns: self.running_ns.wrapping_sub(earlier.running_ns),
        }
    }
}

/// How to attach a counter.
#[derive(Clone, Copy, Debug)]
pub enum Target {
    /// The calling thread only, counting from now.
    ThisThread,
    /// A stopped child that has not exec'd yet: counts start at exec and
    /// follow its threads and children.
    ChildAtExec(libc::pid_t),
}

impl Counter {
    pub fn open(ev: &EventSpec, target: Target) -> io::Result<Counter> {
        let mut flags = FLAG_EXCLUDE_KERNEL | FLAG_EXCLUDE_HV;
        let pid = match target {
            Target::ThisThread => 0,
            Target::ChildAtExec(pid) => {
                flags |= FLAG_DISABLED | FLAG_INHERIT | FLAG_ENABLE_ON_EXEC;
                pid
            }
        };
        let attr = PerfEventAttr {
            type_: ev.type_,
            size: std::mem::size_of::<PerfEventAttr>() as u32,
            config: ev.config,
            read_format: FORMAT_TOTAL_TIME_ENABLED | FORMAT_TOTAL_TIME_RUNNING,
            flags,
            ..Default::default()
        };
        // SAFETY: attr is a valid, fully initialised perf_event_attr of the
        // size it declares; the other arguments are plain integers.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                &raw const attr,
                pid,
                -1 as libc::c_int,
                -1 as libc::c_int,
                PERF_FLAG_FD_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the syscall returned a new fd that nothing else owns.
        let file = unsafe { File::from_raw_fd(fd as RawFd) };
        Ok(Counter {
            name: ev.name.clone(),
            file,
        })
    }

    pub fn read(&self) -> io::Result<Reading> {
        let mut buf = [0u8; 24];
        (&self.file).read_exact(&mut buf)?;
        let w = |i: usize| u64::from_ne_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap_or([0; 8]));
        Ok(Reading {
            value: w(0),
            enabled_ns: w(1),
            running_ns: w(2),
        })
    }
}

/// Open each event on the calling thread; failures are returned per event.
pub fn open_this_thread(events: &[EventSpec]) -> Vec<(String, io::Result<Counter>)> {
    events
        .iter()
        .map(|e| (e.name.clone(), Counter::open(e, Target::ThisThread)))
        .collect()
}

/// Read every counter that opened: name -> reading.
pub fn read_all(counters: &[(String, io::Result<Counter>)]) -> Vec<(String, Option<Reading>)> {
    counters
        .iter()
        .map(|(n, c)| (n.clone(), c.as_ref().ok().and_then(|c| c.read().ok())))
        .collect()
}
