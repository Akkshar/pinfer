//! The samplers against the independent numpy reference
//! (`harness/sampling_ref.py`, which wrote `data/sampling_cases.json`):
//! kept token ids exactly, final probabilities within 1e-6, seeded draws
//! exactly.

use pinfer_sample::{Rng, Sampler, SamplerConfig, filtered};
use serde_json::Value;

fn cases() -> Value {
    serde_json::from_str(include_str!("data/sampling_cases.json")).expect("valid JSON")
}

fn config(v: &Value) -> SamplerConfig {
    let f = |k: &str| v[k].as_f64().unwrap_or_else(|| panic!("config.{k}")) as f32;
    SamplerConfig {
        temperature: f("temperature"),
        top_k: v["top_k"].as_i64().expect("top_k") as i32,
        top_p: f("top_p"),
        min_p: f("min_p"),
        repeat_penalty: f("repeat_penalty"),
        frequency_penalty: f("frequency_penalty"),
        presence_penalty: f("presence_penalty"),
        repeat_last_n: v["repeat_last_n"].as_u64().expect("repeat_last_n") as usize,
        seed: v["seed"].as_u64().expect("seed"),
    }
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("int") as u32)
        .collect()
}

#[test]
fn rng_matches_reference() {
    let doc = cases();
    let mut r = Rng::new(0);
    for want in doc["rng_seed0_u64"].as_array().expect("array") {
        let want: u64 = want.as_str().expect("string").parse().expect("u64");
        assert_eq!(r.next_u64(), want);
    }
}

#[test]
fn samplers_match_reference() {
    let doc = cases();
    let list = doc["cases"].as_array().expect("cases");
    assert!(list.len() >= 30);
    for case in list {
        let name = case["name"].as_str().expect("name");
        let logits: Vec<f32> = case["logits"]
            .as_array()
            .expect("logits")
            .iter()
            .map(|x| x.as_f64().expect("float") as f32)
            .collect();
        let history = u32s(&case["history"]);
        let cfg = config(&case["config"]);

        let got = filtered(&logits, &history, &cfg);
        let ids: Vec<u32> = got.iter().map(|c| c.id).collect();
        assert_eq!(ids, u32s(&case["ids"]), "{name}: kept ids");
        for (c, want) in got.iter().zip(case["probs"].as_array().expect("probs")) {
            let want = want.as_f64().expect("prob");
            assert!(
                (f64::from(c.p) - want).abs() < 1e-6,
                "{name}: token {} p {} vs {want}",
                c.id,
                c.p
            );
        }

        let mut s = Sampler::new(cfg);
        for &t in &history {
            s.accept(t);
        }
        let draws: Vec<u32> = (0..case["draws"].as_array().expect("draws").len())
            .map(|_| s.sample(&logits))
            .collect();
        assert_eq!(draws, u32s(&case["draws"]), "{name}: seeded draws");
    }
}
