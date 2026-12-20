//! `pinfer dump`: run the f32 reference forward over a prompts file and write
//! the golden layout (`harness/reference.py` writes the same one, so
//! `harness/compare.py` can diff the two directories).
//!
//! Per prompt `<out>/<id>/`:
//!
//! * `ids.npy` `[T]` i32: the prompt tokens;
//! * `logits.npy` `[T, vocab]` f32: logits at every position;
//! * `hidden.npy` `[layers + 2, T, n_embd]` f32: stage 0 is the embedding,
//!   stages `1..=layers` the layer outputs, the last the final RMSNorm;
//! * `greedy_ids.npy` `[N]` i32: the greedy continuation;
//! * `greedy_top_ids.npy` `[N, k]` i32 and `greedy_top_logits.npy` `[N, k]`
//!   f32: the best `k` candidates at each greedy step.
//!
//! `<out>/dump.json` records what produced them and how long it took.
//!
//! The prompts file is `{"prompts": [{"id": "...", "ids": [..]}, ...],
//! "greedy_new_tokens": 128}`. A prompt may carry `"text"` instead of
//! `"ids"`; it is then encoded with the tokenizer stored in the GGUF.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pinfer_gguf::GgufFile;
use pinfer_model::{KvCache, LogitsAt, Model, Taps, greedy_continue, npy};
use pinfer_tok::Tokenizer;
use serde_json::{Value, json};

type BoxError = Box<dyn std::error::Error>;

pub struct Options {
    pub prompts: PathBuf,
    pub out: PathBuf,
    /// Overrides `greedy_new_tokens` of the prompts file.
    pub greedy: Option<usize>,
    pub threads: Option<usize>,
    pub topk: usize,
    /// Context capacity; default is the longest prompt plus the greedy tokens.
    pub ctx: Option<usize>,
    /// Only these prompt ids (comma separated); default all.
    pub only: Option<String>,
    pub numerics: crate::common::NumericsArg,
}

struct Prompt {
    id: String,
    ids: Vec<u32>,
}

pub fn run(model_path: &Path, opts: &Options) -> Result<(), BoxError> {
    let spec: Value = serde_json::from_str(&fs::read_to_string(&opts.prompts)?)
        .map_err(|e| format!("{}: {e}", opts.prompts.display()))?;
    let greedy_n = match opts.greedy {
        Some(n) => n,
        None => spec
            .get("greedy_new_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
    };
    let only: Option<BTreeSet<&str>> = opts.only.as_deref().map(|s| s.split(',').collect());
    let mut prompts = parse_prompts(&spec, model_path)?;
    if let Some(only) = &only {
        for want in only {
            if !prompts.iter().any(|p| p.id == *want) {
                return Err(format!("--ids: no prompt with id {want:?}").into());
            }
        }
        prompts.retain(|p| only.contains(p.id.as_str()));
    }
    if prompts.is_empty() {
        return Err("no prompts to run".into());
    }

    let mut model = Model::open(model_path)?;
    if let Some(n) = opts.threads {
        model.set_threads(n);
    }
    model.set_numerics(opts.numerics.into());
    if model.numerics() == pinfer_model::Numerics::Quant {
        model.repack()?;
    }
    let cfg = model.config().clone();
    let longest = prompts.iter().map(|p| p.ids.len()).max().unwrap_or(0);
    let capacity = opts.ctx.unwrap_or(longest + greedy_n);
    if capacity < longest + greedy_n {
        return Err(format!(
            "--ctx {capacity} is smaller than the longest prompt ({longest}) plus {greedy_n} greedy tokens"
        )
        .into());
    }
    fs::create_dir_all(&opts.out)?;

    let stages = cfg.n_layers + 2;
    let mut report = Vec::new();
    let t_all = Instant::now();
    for p in &prompts {
        let t = p.ids.len();
        let dir = opts.out.join(&p.id);
        fs::create_dir_all(&dir)?;
        let mut cache: KvCache = model.new_cache(capacity);
        let mut taps = Taps::default();

        let t0 = Instant::now();
        let logits = model.forward(&mut cache, &p.ids, LogitsAt::All, Some(&mut taps))?;
        let prefill = t0.elapsed();
        if logits.len() != t * cfg.vocab {
            return Err("forward returned an unexpected number of logits".into());
        }

        let mut hidden = Vec::with_capacity(stages * t * cfg.n_embd);
        hidden.extend_from_slice(&taps.embed);
        for layer in &taps.layers {
            hidden.extend_from_slice(layer);
        }
        hidden.extend_from_slice(&taps.final_norm);
        if hidden.len() != stages * t * cfg.n_embd {
            return Err("forward returned an unexpected number of hidden states".into());
        }

        let ids_i32: Vec<i32> = p.ids.iter().map(|&x| x as i32).collect();
        npy::write_i32(&dir.join("ids.npy"), &[t], &ids_i32)?;
        npy::write_f32(&dir.join("logits.npy"), &[t, cfg.vocab], &logits)?;
        npy::write_f32(&dir.join("hidden.npy"), &[stages, t, cfg.n_embd], &hidden)?;

        let mut decode_ms = 0.0;
        let mut greedy_ids = Vec::new();
        if greedy_n > 0 {
            let last = &logits[(t - 1) * cfg.vocab..];
            let t1 = Instant::now();
            let steps = greedy_continue(&model, &mut cache, last, greedy_n, opts.topk)?;
            decode_ms = t1.elapsed().as_secs_f64() * 1e3;
            let k = opts.topk;
            let mut top_ids = Vec::with_capacity(greedy_n * k);
            let mut top_logits = Vec::with_capacity(greedy_n * k);
            for s in &steps {
                greedy_ids.push(s.token as i32);
                for j in 0..k {
                    let (id, v) = s.top.get(j).copied().unwrap_or((0, f32::NAN));
                    top_ids.push(id as i32);
                    top_logits.push(v);
                }
            }
            npy::write_i32(&dir.join("greedy_ids.npy"), &[greedy_n], &greedy_ids)?;
            npy::write_i32(&dir.join("greedy_top_ids.npy"), &[greedy_n, k], &top_ids)?;
            npy::write_f32(
                &dir.join("greedy_top_logits.npy"),
                &[greedy_n, k],
                &top_logits,
            )?;
        }
        let prefill_ms = prefill.as_secs_f64() * 1e3;
        eprintln!(
            "{}: {t} tokens, prefill {prefill_ms:.0} ms, {greedy_n} greedy in {decode_ms:.0} ms",
            p.id
        );
        report.push(json!({
            "id": p.id,
            "n_tokens": t,
            "prefill_ms": prefill_ms,
            "greedy_tokens": greedy_n,
            "decode_ms": decode_ms,
        }));
    }

    let meta = json!({
        "tool": "pinfer dump",
        "version": env!("CARGO_PKG_VERSION"),
        "isa": pinfer_kernels::active_isa().to_string(),
        "model": model_path.file_name().map(|n| n.to_string_lossy().into_owned()),
        "model_bytes": fs::metadata(model_path)?.len(),
        "arch": format!("{:?}", cfg.arch),
        "n_layers": cfg.n_layers,
        "n_embd": cfg.n_embd,
        "vocab": cfg.vocab,
        "threads": opts.threads,
        "numerics": opts.numerics.name(),
        "prompts_file": opts.prompts.file_name().map(|n| n.to_string_lossy().into_owned()),
        "greedy_new_tokens": greedy_n,
        "topk": opts.topk,
        "ctx": capacity,
        "hidden_stages": ["embed", "layer 1..n_layers", "final_norm"],
        "total_seconds": t_all.elapsed().as_secs_f64(),
        "prompts": report,
    });
    fs::write(
        opts.out.join("dump.json"),
        serde_json::to_string_pretty(&meta)? + "\n",
    )?;
    Ok(())
}

fn parse_prompts(spec: &Value, model_path: &Path) -> Result<Vec<Prompt>, BoxError> {
    let list = spec
        .get("prompts")
        .and_then(Value::as_array)
        .ok_or("prompts file: missing \"prompts\" array")?;
    let mut tok: Option<Tokenizer> = None;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for (n, item) in list.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("prompt {n}: missing \"id\""))?
            .to_string();
        if id.is_empty() || id.contains(['/', '\\', ':']) || id.starts_with('.') {
            return Err(format!("prompt {n}: id {id:?} is not a plain name").into());
        }
        if !seen.insert(id.clone()) {
            return Err(format!("prompt id {id:?} is used twice").into());
        }
        let ids: Vec<u32> = if let Some(arr) = item.get("ids").and_then(Value::as_array) {
            arr.iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| format!("prompt {id:?}: bad token id {v}"))
                })
                .collect::<Result<_, _>>()?
        } else if let Some(text) = item.get("text").and_then(Value::as_str) {
            if tok.is_none() {
                let file = GgufFile::open(model_path)?;
                tok = Some(Tokenizer::from_gguf(&file)?);
            }
            tok.as_ref()
                .ok_or("tokenizer unavailable")?
                .encode_with(text, true)?
        } else {
            return Err(format!("prompt {id:?}: needs \"ids\" or \"text\"").into());
        };
        if ids.is_empty() {
            return Err(format!("prompt {id:?}: empty").into());
        }
        out.push(Prompt { id, ids });
    }
    Ok(out)
}
