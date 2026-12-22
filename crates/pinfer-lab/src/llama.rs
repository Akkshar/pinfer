//! Parse `llama-bench -o jsonl` output: one JSON object per test.

use serde::Serialize;
use serde_json::Value;

use crate::spec::Test;

#[derive(Clone, Debug, Serialize)]
pub struct TestResult {
    /// "pp512" / "tg128" / "tg128@d2048".
    pub test: String,
    /// Mean tokens/s over llama-bench's repetitions (1 rep per run here).
    pub avg_ts: f64,
    pub samples_ts: Vec<f64>,
    /// The full llama-bench record, kept verbatim.
    pub raw: Value,
}

fn as_u64(v: &Value, k: &str) -> u64 {
    v.get(k).and_then(Value::as_u64).unwrap_or(0)
}

/// Every test record in llama-bench's stdout. Non-JSON lines are skipped.
pub fn parse_jsonl(stdout: &str) -> Vec<TestResult> {
    stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l.trim()).ok())
        .filter(|v| v.is_object())
        .filter_map(|v| {
            let (np, ng) = (as_u64(&v, "n_prompt"), as_u64(&v, "n_gen"));
            let test = match (np, ng) {
                (p, 0) if p > 0 => format!("pp{p}"),
                (0, g) if g > 0 => format!("tg{g}"),
                (p, g) if p > 0 && g > 0 => format!("pg{p},{g}"),
                _ => return None,
            };
            // A test at a depth is another test: never report it as depth 0.
            let test = match as_u64(&v, "n_depth") {
                0 => test,
                d => format!("{test}@d{d}"),
            };
            let avg_ts = v.get("avg_ts").and_then(Value::as_f64)?;
            let samples_ts = v
                .get("samples_ts")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            Some(TestResult {
                test,
                avg_ts,
                samples_ts,
                raw: v,
            })
        })
        .collect()
}

/// True if every expected test is present with a finite, positive rate.
pub fn has_all(results: &[TestResult], expected: &[Test]) -> bool {
    expected.iter().all(|t| {
        results
            .iter()
            .any(|r| r.test == t.name() && r.avg_ts.is_finite() && r.avg_ts > 0.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const OUT: &str = r#"{"build_commit": "unknown", "n_threads": 2, "n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ns": 3000000000, "avg_ts": 170.5, "stddev_ts": 0.0, "samples_ns": [ 3000000000 ],"samples_ts": [ 170.5 ]}
some stray log line
{"build_commit": "unknown", "n_threads": 2, "n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 27.9, "samples_ts": [ 27.9 ]}
"#;

    #[test]
    fn parses_both_tests() {
        let r = parse_jsonl(OUT);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].test, "pp512");
        assert_eq!(r[0].avg_ts, 170.5);
        assert_eq!(r[1].test, "tg128");
        assert_eq!(r[1].samples_ts, vec![27.9]);
        assert_eq!(r[1].raw["n_threads"], 2);
        assert!(has_all(&r, &[Test::Prompt(512), Test::Gen(128)]));
        assert!(!has_all(&r, &[Test::Gen(256)]));
        assert!(!has_all(&r[..1], &[Test::Prompt(512), Test::Gen(128)]));
    }

    #[test]
    fn depth_is_part_of_the_name() {
        let deep = OUT.replace(
            r#""n_depth": 0, "avg_ts": 27.9"#,
            r#""n_depth": 2048, "avg_ts": 20.1"#,
        );
        let r = parse_jsonl(&deep);
        assert_eq!(r[1].test, "tg128@d2048");
        assert!(has_all(&r, &[Test::GenAt(128, 2048)]));
        assert!(!has_all(&r, &[Test::Gen(128)]));
    }
}
