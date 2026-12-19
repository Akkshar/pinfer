//! The 1 Hz thermal logger (PLAN.md §4.1 "Environment", §4.3).
//!
//! Per sample: SoC temperature, cpufreq, fan state and rpm, the rpi_volt
//! under-voltage alarm, and from the VideoCore firmware `get_throttled` and
//! the measured ARM clock. The firmware values come straight from the
//! `/dev/vcio` mailbox (the property interface vcgencmd also uses), which
//! costs one ioctl instead of two fork/execs per second; spawning
//! `vcgencmd` is the fallback.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::gates::GateSample;
use crate::procfs::read_trim;

/// `_IOWR(100, 0, char *)` on a 64-bit kernel.
const IOCTL_MBOX_PROPERTY: u64 = 0xC008_6400;
const TAG_GET_THROTTLED: u32 = 0x0003_0046;
const TAG_GET_CLOCK_MEASURED: u32 = 0x0003_0047;
const CLOCK_ID_ARM: u32 = 3;

/// The firmware mailbox.
pub struct Vcio {
    file: File,
}

impl Vcio {
    pub fn open() -> io::Result<Vcio> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/vcio")?;
        Ok(Vcio { file })
    }

    /// One property tag; returns the value words.
    fn property(&self, tag: u32, req: &[u32], value_words: usize) -> io::Result<Vec<u32>> {
        let words = value_words.max(req.len());
        let mut buf = vec![0u32; 6 + words];
        let len = buf.len();
        buf[0] = (len * 4) as u32;
        buf[1] = 0; // process request
        buf[2] = tag;
        buf[3] = (words * 4) as u32;
        buf[4] = 0; // request
        buf[5..5 + req.len()].copy_from_slice(req);
        // buf[len - 1] = 0 is the end tag.
        // SAFETY: buf is a properly sized, initialised property message that
        // the driver reads and overwrites in place (its size is in buf[0]).
        let r = unsafe {
            libc::ioctl(
                self.file.as_raw_fd(),
                IOCTL_MBOX_PROPERTY as _,
                buf.as_mut_ptr(),
            )
        };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        if buf[1] != 0x8000_0000 || buf[4] & 0x8000_0000 == 0 {
            return Err(io::Error::other(format!(
                "mailbox tag 0x{tag:08x}: status 0x{:08x}/0x{:08x}",
                buf[1], buf[4]
            )));
        }
        Ok(buf[5..5 + words].to_vec())
    }

    /// `vcgencmd get_throttled` (passing 0 leaves the sticky bits alone).
    pub fn throttled(&self) -> io::Result<u32> {
        Ok(self.property(TAG_GET_THROTTLED, &[0], 1)?[0])
    }

    /// `vcgencmd measure_clock arm`, in Hz.
    pub fn arm_clock_hz(&self) -> io::Result<u64> {
        let v = self.property(TAG_GET_CLOCK_MEASURED, &[CLOCK_ID_ARM, 0], 2)?;
        Ok(u64::from(v[1]))
    }
}

fn vcgencmd(args: &[&str]) -> Option<String> {
    let out = Command::new("vcgencmd").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    Some(s.split_once('=')?.1.trim().to_string())
}

/// `vcgencmd get_throttled` by subprocess.
pub fn vcgencmd_throttled() -> Option<u32> {
    let s = vcgencmd(&["get_throttled"])?;
    u32::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

/// `vcgencmd measure_clock arm` by subprocess.
pub fn vcgencmd_arm_hz() -> Option<u64> {
    vcgencmd(&["measure_clock", "arm"])?.parse().ok()
}

/// One logger sample.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Sample {
    pub run_id: String,
    /// Seconds since the session's monotonic base.
    pub t_mono_s: f64,
    /// Pi wall clock (ms since epoch; the Pi's clock is ~27 h behind).
    pub pi_unix_ms: i64,
    pub temp_mc: Option<i64>,
    pub cur_khz: Option<u64>,
    pub fan_state: Option<u32>,
    pub fan_rpm: Option<u32>,
    pub volt_lcrit_alarm: Option<u32>,
    pub throttled: Option<u32>,
    pub arm_hz: Option<u64>,
}

impl Sample {
    pub fn gate(&self) -> GateSample {
        GateSample {
            temp_c: self.temp_mc.map(|m| m as f64 / 1000.0),
            throttled: self.throttled,
            arm_hz: self.arm_hz,
        }
    }

    pub const CSV_HEADER: &'static str = "run_id,t_mono_s,pi_unix_ms,temp_mC,cur_khz,fan_state,fan_rpm,volt_lcrit_alarm,throttled,arm_hz";

    pub fn csv(&self) -> String {
        fn o<T: ToString>(v: Option<T>) -> String {
            v.map(|x| x.to_string()).unwrap_or_default()
        }
        format!(
            "{},{:.3},{},{},{},{},{},{},{},{}",
            self.run_id,
            self.t_mono_s,
            self.pi_unix_ms,
            o(self.temp_mc),
            o(self.cur_khz),
            o(self.fan_state),
            o(self.fan_rpm),
            o(self.volt_lcrit_alarm),
            self.throttled
                .map(|t| format!("0x{t:x}"))
                .unwrap_or_default(),
            o(self.arm_hz)
        )
    }
}

/// Where each reading comes from on this machine.
pub struct Sensors {
    temp: PathBuf,
    cur_freq: PathBuf,
    fan_state: PathBuf,
    fan_rpm: Option<PathBuf>,
    volt_alarm: Option<PathBuf>,
    vcio: Option<Vcio>,
    vcgencmd_ok: bool,
}

fn hwmon_by_name(name: &str) -> Option<PathBuf> {
    std::fs::read_dir("/sys/class/hwmon")
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| read_trim(&p.join("name").to_string_lossy()).as_deref() == Some(name))
}

fn read_num<T: std::str::FromStr>(p: &Path) -> Option<T> {
    read_trim(&p.to_string_lossy())?.parse().ok()
}

impl Sensors {
    pub fn discover() -> Sensors {
        let vcio = Vcio::open().ok().filter(|v| v.throttled().is_ok());
        let vcgencmd_ok = vcio.is_none() && vcgencmd_throttled().is_some();
        Sensors {
            temp: "/sys/class/thermal/thermal_zone0/temp".into(),
            cur_freq: "/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq".into(),
            fan_state: "/sys/class/thermal/cooling_device0/cur_state".into(),
            fan_rpm: hwmon_by_name("pwmfan").map(|p| p.join("fan1_input")),
            volt_alarm: hwmon_by_name("rpi_volt").map(|p| p.join("in0_lcrit_alarm")),
            vcio,
            vcgencmd_ok,
        }
    }

    /// "vcio", "vcgencmd" or "none" (runs are then throttle-unverified).
    pub fn firmware_source(&self) -> &'static str {
        if self.vcio.is_some() {
            "vcio"
        } else if self.vcgencmd_ok {
            "vcgencmd"
        } else {
            "none"
        }
    }

    pub fn throttled(&self) -> Option<u32> {
        match &self.vcio {
            Some(v) => v.throttled().ok(),
            None if self.vcgencmd_ok => vcgencmd_throttled(),
            None => None,
        }
    }

    pub fn arm_hz(&self) -> Option<u64> {
        match &self.vcio {
            Some(v) => v.arm_clock_hz().ok(),
            None if self.vcgencmd_ok => vcgencmd_arm_hz(),
            None => None,
        }
    }

    pub fn temp_c(&self) -> Option<f64> {
        read_num::<i64>(&self.temp).map(|m| m as f64 / 1000.0)
    }

    pub fn sample(&self, base: Instant, run_id: &str) -> Sample {
        Sample {
            run_id: run_id.to_string(),
            t_mono_s: base.elapsed().as_secs_f64(),
            pi_unix_ms: crate::timefmt::now_unix_ms(),
            temp_mc: read_num(&self.temp),
            cur_khz: read_num(&self.cur_freq),
            fan_state: read_num(&self.fan_state),
            fan_rpm: self.fan_rpm.as_deref().and_then(read_num),
            volt_lcrit_alarm: self.volt_alarm.as_deref().and_then(read_num),
            throttled: self.throttled(),
            arm_hz: self.arm_hz(),
        }
    }
}

struct Shared {
    run_id: String,
    samples: Vec<Sample>,
}

/// A background 1 Hz logger writing a CSV and keeping samples in memory.
pub struct Logger {
    stop: Arc<AtomicBool>,
    shared: Arc<Mutex<Shared>>,
    handle: Option<JoinHandle<()>>,
    pub base: Instant,
}

impl Logger {
    /// Start sampling every `period`, appending to `csv_path`. The thread
    /// pins itself to `cpu` if given.
    pub fn start(
        sensors: Sensors,
        csv_path: &Path,
        period: Duration,
        cpu: Option<usize>,
    ) -> io::Result<Logger> {
        let new = !csv_path.exists();
        let mut out = BufWriter::new(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(csv_path)?,
        );
        if new {
            writeln!(out, "{}", Sample::CSV_HEADER)?;
        }
        let base = Instant::now();
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Mutex::new(Shared {
            run_id: "-".into(),
            samples: Vec::new(),
        }));
        let (stop2, shared2) = (stop.clone(), shared.clone());
        let handle = std::thread::Builder::new()
            .name("thermal".into())
            .spawn(move || {
                if let Some(c) = cpu {
                    let _ = crate::cpus::pin_current_thread(&[c]);
                }
                let mut next = Instant::now();
                while !stop2.load(Ordering::Relaxed) {
                    let run_id = shared2.lock().map(|s| s.run_id.clone()).unwrap_or_default();
                    let s = sensors.sample(base, &run_id);
                    let _ = writeln!(out, "{}", s.csv());
                    let _ = out.flush();
                    if let Ok(mut sh) = shared2.lock() {
                        sh.samples.push(s);
                    }
                    next += period;
                    let now = Instant::now();
                    if next > now {
                        std::thread::sleep(next - now);
                    } else {
                        next = now;
                    }
                }
            })?;
        Ok(Logger {
            stop,
            shared,
            handle: Some(handle),
            base,
        })
    }

    /// Label the following samples with this run id ("-" between runs).
    pub fn set_run(&self, run_id: &str) {
        if let Ok(mut s) = self.shared.lock() {
            s.run_id = run_id.to_string();
        }
    }

    /// Samples taken at or after `t_mono_s` (seconds since `base`).
    pub fn since(&self, t_mono_s: f64) -> Vec<Sample> {
        self.shared
            .lock()
            .map(|s| {
                s.samples
                    .iter()
                    .filter(|x| x.t_mono_s >= t_mono_s)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn latest(&self) -> Option<Sample> {
        self.shared.lock().ok()?.samples.last().cloned()
    }

    /// Drop samples older than `t_mono_s` to bound memory in long sessions.
    pub fn trim_before(&self, t_mono_s: f64) {
        if let Ok(mut s) = self.shared.lock() {
            s.samples.retain(|x| x.t_mono_s >= t_mono_s);
        }
    }

    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Logger {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
