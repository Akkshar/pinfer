//! Campaign specs: `campaigns/<name>.toml` (PLAN.md §4.4 rule 2).
//!
//! A spec lists the engines (each a llama-bench build for M1), the model
//! files with their sha256, the thread counts and tests, N, the order seed
//! and the gate thresholds. Real campaigns run only from a committed spec;
//! `kind = "pilot"` campaigns may run from a dirty tree and are never
//! reported as results.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::gates::Gates;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub campaign: Campaign,
    #[serde(default)]
    pub gates: Gates,
    pub matrix: Matrix,
    #[serde(default)]
    pub ceilings: Option<Ceilings>,
    #[serde(rename = "engine")]
    pub engines: Vec<Engine>,
    #[serde(rename = "model")]
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Campaign {
    /// Directory name under the runs root and under `data/raw/`.
    pub name: String,
    /// "pilot" or "baseline" (or "results" later).
    pub kind: String,
    #[serde(default)]
    pub description: String,
    /// Valid runs per cell.
    pub n: u32,
    /// Seed for the per-round shuffles.
    pub order_seed: u64,
    /// `uname -r` the campaign must run on; required unless kind = "pilot".
    #[serde(default)]
    pub expect_kernel: Option<String>,
    /// A runner session stops starting new runs after this many minutes.
    #[serde(default = "default_block_minutes")]
    pub max_block_minutes: u64,
    /// A run is killed after this long.
    #[serde(default = "default_run_timeout")]
    pub run_timeout_s: u64,
    /// Attempts per run id before it is given up (invalid runs are retried).
    #[serde(default = "default_attempts")]
    pub max_attempts: u32,
    /// Discarded warm-up runs at the start of each session.
    #[serde(default = "default_warmups")]
    pub session_warmups: u32,
}

fn default_block_minutes() -> u64 {
    170
}
fn default_run_timeout() -> u64 {
    900
}
fn default_attempts() -> u32 {
    3
}
fn default_warmups() -> u32 {
    1
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Matrix {
    pub threads: Vec<u32>,
    /// llama-bench tests run in one invocation, e.g. ["pp512", "tg128"].
    pub tests: Vec<String>,
    /// CPU set per thread count ("2" = [2, 3]); defaults to PLAN.md §3.5.
    #[serde(default)]
    pub cpusets: BTreeMap<String, Vec<usize>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Ceilings {
    pub membw_bin: String,
    pub membw_args: Vec<String>,
    pub peakops_bin: String,
    pub peakops_args: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Engine {
    pub name: String,
    /// Only "llama-bench" in M1.
    pub kind: String,
    pub bin: String,
    /// "omp": process affinity + OMP_PROC_BIND/OMP_PLACES from `env`;
    /// "cpumask": process affinity + `-C <mask> --cpu-strict 1`.
    pub pinning: String,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub args: Vec<String>,
    /// Free text: build flags, tag.
    #[serde(default)]
    pub build: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub name: String,
    pub file: String,
    pub sha256: String,
    pub size: u64,
    #[serde(default)]
    pub quant: String,
}

/// A parsed test name: pp<N>, tg<N>, or tg<N>@d<D> (N tokens decoded from a
/// cache already holding D tokens; filling it is not timed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Test {
    Prompt(u32),
    Gen(u32),
    GenAt(u32, u32),
}

impl Test {
    pub fn parse(s: &str) -> Result<Test, String> {
        let num = |t: &str| t.parse::<u32>().ok().filter(|&n| n > 0);
        if let Some((g, d)) = s.split_once("@d") {
            return match (g.strip_prefix("tg").and_then(num), num(d)) {
                (Some(n), Some(d)) => Ok(Test::GenAt(n, d)),
                _ => Err(format!("unsupported test {s:?} (want tgN@dD)")),
            };
        }
        if let Some(n) = s.strip_prefix("pp").and_then(num) {
            Ok(Test::Prompt(n))
        } else if let Some(n) = s.strip_prefix("tg").and_then(num) {
            Ok(Test::Gen(n))
        } else {
            Err(format!("unsupported test {s:?} (want ppN, tgN or tgN@dD)"))
        }
    }

    pub fn name(&self) -> String {
        match self {
            Test::Prompt(n) => format!("pp{n}"),
            Test::Gen(n) => format!("tg{n}"),
            Test::GenAt(n, d) => format!("tg{n}@d{d}"),
        }
    }

    /// Tokens already in the cache when the timed part starts.
    pub fn depth(&self) -> u32 {
        match self {
            Test::GenAt(_, d) => *d,
            _ => 0,
        }
    }
}

/// Expand a leading `~/` with `home`.
pub fn expand_home(p: &str, home: &str) -> String {
    match p.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", home.trim_end_matches('/')),
        None => p.to_string(),
    }
}

fn safe_name(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

impl Spec {
    pub fn parse(text: &str) -> Result<Spec, String> {
        let spec: Spec = toml::from_str(text).map_err(|e| format!("spec: {e}"))?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), String> {
        let c = &self.campaign;
        if !safe_name(&c.name) {
            return Err(format!("campaign.name {:?}: use [A-Za-z0-9._-]", c.name));
        }
        if !matches!(c.kind.as_str(), "pilot" | "baseline" | "results") {
            return Err(format!(
                "campaign.kind {:?}: pilot|baseline|results",
                c.kind
            ));
        }
        if c.kind != "pilot" && c.expect_kernel.is_none() {
            return Err("campaign.expect_kernel is required unless kind = \"pilot\"".into());
        }
        if c.n == 0 || c.max_attempts == 0 {
            return Err("campaign.n and campaign.max_attempts must be >= 1".into());
        }
        if self.engines.is_empty() || self.models.is_empty() || self.matrix.threads.is_empty() {
            return Err("need at least one engine, model and thread count".into());
        }
        if self.matrix.tests.is_empty() {
            return Err("matrix.tests is empty".into());
        }
        let mut depths = std::collections::BTreeSet::new();
        for t in &self.matrix.tests {
            depths.insert(Test::parse(t)?.depth());
        }
        // llama-bench runs every -p and -n at every -d: a second depth in one
        // process would add tests the spec does not list.
        if depths.len() > 1 {
            return Err("matrix.tests: one spec holds tests of one depth only".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for e in &self.engines {
            if !safe_name(&e.name) || !seen.insert(format!("e:{}", e.name)) {
                return Err(format!("engine name {:?} bad or repeated", e.name));
            }
            if e.kind != "llama-bench" {
                return Err(format!("engine {}: kind must be llama-bench", e.name));
            }
            if !matches!(e.pinning.as_str(), "omp" | "cpumask") {
                return Err(format!("engine {}: pinning omp|cpumask", e.name));
            }
        }
        for m in &self.models {
            if !safe_name(&m.name) || !seen.insert(format!("m:{}", m.name)) {
                return Err(format!("model name {:?} bad or repeated", m.name));
            }
            if m.sha256.len() != 64 || !m.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(format!("model {}: sha256 must be 64 hex digits", m.name));
            }
        }
        for &t in &self.matrix.threads {
            if t == 0 {
                return Err("thread count 0".into());
            }
            if self.cpuset(t).len() != t as usize {
                return Err(format!("cpuset for T={t} must have {t} CPUs"));
            }
        }
        Ok(())
    }

    /// The CPU set for `threads`.
    pub fn cpuset(&self, threads: u32) -> Vec<usize> {
        self.matrix
            .cpusets
            .get(&threads.to_string())
            .cloned()
            .unwrap_or_else(|| crate::cpus::default_cpuset(threads))
    }

    pub fn tests(&self) -> Vec<Test> {
        self.matrix
            .tests
            .iter()
            .filter_map(|t| Test::parse(t).ok())
            .collect()
    }

    /// The llama-bench argv (without the binary) for one run.
    pub fn llama_args(&self, engine: &Engine, model_path: &str, threads: u32) -> Vec<String> {
        let tests = self.tests();
        let join = |v: Vec<u32>| {
            if v.is_empty() {
                "0".to_string()
            } else {
                v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
            }
        };
        let pp = join(
            tests
                .iter()
                .filter_map(|t| match t {
                    Test::Prompt(n) => Some(*n),
                    _ => None,
                })
                .collect(),
        );
        let tg = join(
            tests
                .iter()
                .filter_map(|t| match t {
                    Test::Gen(n) | Test::GenAt(n, _) => Some(*n),
                    _ => None,
                })
                .collect(),
        );
        let mut a = vec![
            "-m".to_string(),
            model_path.to_string(),
            "-t".to_string(),
            threads.to_string(),
            "-p".to_string(),
            pp,
            "-n".to_string(),
            tg,
            "-o".to_string(),
            "jsonl".to_string(),
        ];
        if let Some(d) = tests.iter().map(Test::depth).find(|&d| d > 0) {
            a.extend(["-d".to_string(), d.to_string()]);
        }
        a.extend(engine.args.iter().cloned());
        if engine.pinning == "cpumask" {
            a.extend([
                "-C".to_string(),
                crate::cpus::hex_mask(&self.cpuset(threads)),
                "--cpu-strict".to_string(),
                "1".to_string(),
            ]);
        }
        a
    }
}

#[cfg(test)]
pub(crate) const EXAMPLE: &str = r#"
[campaign]
name = "pilot-test"
kind = "pilot"
n = 2
order_seed = 7

[matrix]
threads = [1, 2, 4]
tests = ["pp512", "tg128"]

[[engine]]
name = "llama-default"
kind = "llama-bench"
bin = "~/pi-infer/llama.cpp/build-default/bin/llama-bench"
pinning = "omp"
env = { OMP_PROC_BIND = "close", OMP_PLACES = "cores" }
args = ["-fa", "on", "-r", "1"]

[[engine]]
name = "llama-pthread"
kind = "llama-bench"
bin = "~/pi-infer/llama.cpp/build-pthread/bin/llama-bench"
pinning = "cpumask"
args = ["-fa", "on", "-r", "1"]

[[model]]
name = "qwen3-0.6b-q4_0"
file = "~/pi-infer/models/qwen3-0.6b-q4_0.gguf"
sha256 = "56bc06107c31c0c2d3f8b8a23a86ae97ff67825511772826ad0eef3d057d66c0"
size = 428976256
quant = "Q4_0"
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_campaign_file_parses() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../campaigns");
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            // The folder also holds an output check's prompts (JSON).
            if path.extension().is_none_or(|e| e != "toml") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            if let Err(e) = Spec::parse(&text) {
                panic!("{}: {e}", path.display());
            }
        }
    }

    #[test]
    fn parses_example_and_builds_args() {
        let s = Spec::parse(EXAMPLE).unwrap();
        assert_eq!(s.gates, Gates::default());
        assert_eq!(s.campaign.max_block_minutes, 170);
        let path = expand_home(&s.models[0].file, "/home/akksh");
        assert_eq!(path, "/home/akksh/pi-infer/models/qwen3-0.6b-q4_0.gguf");
        let a = s.llama_args(&s.engines[1], &path, 2);
        let a = a.join(" ");
        assert!(a.starts_with("-m /home/akksh/pi-infer/models/qwen3-0.6b-q4_0.gguf -t 2 -p 512 -n 128 -o jsonl -fa on -r 1"), "{a}");
        assert!(a.ends_with("-C 0xc --cpu-strict 1"), "{a}");
        let a0 = s.llama_args(&s.engines[0], &path, 4).join(" ");
        assert!(!a0.contains("--cpu-strict"), "{a0}");
    }

    #[test]
    fn rejects_bad_specs() {
        let bad = EXAMPLE.replace("kind = \"pilot\"", "kind = \"baseline\"");
        assert!(Spec::parse(&bad).unwrap_err().contains("expect_kernel"));
        let bad = EXAMPLE.replace("tests = [\"pp512\", \"tg128\"]", "tests = [\"pg512\"]");
        assert!(Spec::parse(&bad).is_err());
        let bad = EXAMPLE.replace("pinning = \"omp\"", "pinning = \"none\"");
        assert!(Spec::parse(&bad).is_err());
        let bad = EXAMPLE.replace("order_seed = 7", "order_seed = 7\nbogus = 1");
        assert!(Spec::parse(&bad).is_err());
        let bad = EXAMPLE.replace("56bc06", "zz");
        assert!(Spec::parse(&bad).is_err());
    }

    #[test]
    fn tests_parse() {
        assert_eq!(Test::parse("pp512").unwrap(), Test::Prompt(512));
        assert_eq!(Test::parse("tg128").unwrap(), Test::Gen(128));
        assert!(Test::parse("tg0").is_err());
        assert!(Test::parse("pp").is_err());
        assert_eq!(Test::Gen(128).name(), "tg128");
        let t = Test::parse("tg128@d2048").unwrap();
        assert_eq!(t, Test::GenAt(128, 2048));
        assert_eq!(t.name(), "tg128@d2048");
        for bad in ["pp512@d2048", "tg128@d0", "tg128@2048", "tg@d5", "tg128@d"] {
            assert!(Test::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn depth_reaches_the_command_line_and_does_not_mix() {
        let one = EXAMPLE.replace("[\"pp512\", \"tg128\"]", "[\"tg128@d2048\"]");
        let s = Spec::parse(&one).unwrap();
        let a = s.llama_args(&s.engines[1], "m.gguf", 2).join(" ");
        assert!(
            a.starts_with("-m m.gguf -t 2 -p 0 -n 128 -o jsonl -d 2048 -fa on"),
            "{a}"
        );
        let s0 = Spec::parse(EXAMPLE).unwrap();
        let a0 = s0.llama_args(&s0.engines[1], "m.gguf", 2).join(" ");
        assert!(!a0.contains("-d "), "{a0}");
        let mixed = EXAMPLE.replace("[\"pp512\", \"tg128\"]", "[\"pp512\", \"tg128@d2048\"]");
        assert!(Spec::parse(&mixed).unwrap_err().contains("one depth"));
    }
}
