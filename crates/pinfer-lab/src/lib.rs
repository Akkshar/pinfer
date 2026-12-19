//! Pi-side measurement for pi-infer (PLAN.md §4): the campaign runner,
//! `pinfer-measure` (RSS + PMU), the 1 Hz thermal logger, the validity gates
//! and the shared `~/pi-lock`.
//!
//! The pure parts (gates, spec, schedule, llama-bench parsing, time
//! formatting) build and test on any host. The parts that talk to Linux
//! (`perf_event_open`, fork/exec, `/proc`, `/sys`, `/dev/vcio`) are compiled
//! only on Linux.

pub mod args;
pub mod canary;
pub mod cpus;
pub mod gates;
pub mod llama;
pub mod schedule;
pub mod spec;
pub mod stats;
pub mod timefmt;

#[cfg(target_os = "linux")]
pub mod calib;
#[cfg(target_os = "linux")]
pub mod campaign;
#[cfg(target_os = "linux")]
pub mod lock;
#[cfg(target_os = "linux")]
pub mod measure;
#[cfg(target_os = "linux")]
pub mod perf;
#[cfg(target_os = "linux")]
pub mod procfs;
#[cfg(target_os = "linux")]
pub mod thermal;

/// The project name written into `~/pi-lock`.
pub const PROJECT: &str = "pi-infer";
