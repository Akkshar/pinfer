//! `pinfer eval kld`: score the model against a llama-perplexity
//! `--kl-divergence-base` file on the file's own tokens, and print the
//! statistics llama-perplexity prints (PLAN.md §4.6).
//!
//! Each chunk of `n_ctx` tokens starts from an empty cache; the positions
//! from `n_ctx/2` on are scored, each against the token that follows. With
//! `--save-logits` pinfer's own log-probabilities are written in the same
//! format, so `llama-perplexity --kl-divergence-base <that file>` can score
//! llama.cpp against pinfer as a cross-check of the reader, the writer and
//! the statistics.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use pinfer_model::LogitsAt;
use pinfer_tok::Tokenizer;
use serde_json::json;

use crate::common::{self, BoxError, EngineArgs, NumericsArg};
use crate::kld::{Header, KldAcc, encode_record, read_records, record_len, write_records};

pub struct KldOptions {
    pub base: PathBuf,
    pub chunks: Option<usize>,
    pub threads: Option<usize>,
    pub numerics: NumericsArg,
    pub kv: Option<common::KvArg>,
    pub save_logits: Option<PathBuf>,
    pub check_tokens: Option<PathBuf>,
    pub json: Option<PathBuf>,
    pub stepwise: bool,
    pub fuse: pinfer_model::Fusions,
    pub no_fast: bool,
}

pub fn kld(model_path: &Path, o: &KldOptions) -> Result<(), BoxError> {
    // Not pinned: several evaluations may share a machine.
    let engine = EngineArgs {
        no_pin: true,
        fuse: o.fuse,
        no_fast: o.no_fast,
        ..EngineArgs::default()
    };
    let model = common::load(model_path, o.threads, o.numerics, engine)?;
    let vocab = model.config().vocab;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let mut r = BufReader::with_capacity(1 << 22, File::open(&o.base)?);
    let h = Header::read(&mut r).map_err(|e| format!("{}: {e}", o.base.display()))?;
    if h.n_vocab as usize != vocab {
        return Err(format!(
            "{}: vocabulary of {} tokens, the model has {vocab}",
            o.base.display(),
            h.n_vocab
        )
        .into());
    }
    if let Some(bad) = h.tokens.iter().find(|&&t| t < 0 || t as usize >= vocab) {
        return Err(format!("{}: token {bad} is out of range", o.base.display()).into());
    }
    let n_ctx = h.n_ctx as usize;
    let n_chunk = o
        .chunks
        .map_or(h.n_chunk as usize, |c| c.min(h.n_chunk as usize));
    if n_chunk == 0 {
        return Err("--chunks 0".into());
    }
    let add_bos = tok.add_bos();
    let bos = tok.bos_id();
    if add_bos && bos.is_none() {
        return Err("the tokenizer asks for BOS but has no BOS token".into());
    }

    if let Some(text) = &o.check_tokens {
        // llama-perplexity: common_tokenize(text, add_special = true,
        // parse_special = false).
        let mut ids: Vec<u32> = Vec::new();
        if add_bos {
            ids.extend(bos);
        }
        ids.extend(tok.encode_with(&fs::read_to_string(text)?, false)?);
        let n = h.tokens.len();
        if ids.len() < n {
            return Err(format!(
                "--check-tokens: {} tokens, the base file has {n}",
                ids.len()
            )
            .into());
        }
        if let Some(i) = (0..n).find(|&i| ids[i] != h.tokens[i] as u32) {
            return Err(format!(
                "--check-tokens: token {i} is {} here and {} in the base file",
                ids[i], h.tokens[i]
            )
            .into());
        }
        eprintln!(
            "tokens: the first {n} of {} equal the base file's",
            ids.len()
        );
    }

    let first = h.first();
    let nrec = h.records_per_chunk();
    let rl = record_len(vocab);
    let mut writer = match &o.save_logits {
        Some(p) => {
            let mut w = BufWriter::with_capacity(1 << 22, File::create(p)?);
            Header {
                n_chunk: n_chunk as i32,
                tokens: h.tokens[..n_chunk * n_ctx].to_vec(),
                ..h.clone()
            }
            .write(&mut w)?;
            Some(w)
        }
        None => None,
    };
    let mut out_recs = vec![0u16; if writer.is_some() { nrec * rl } else { 0 }];

    let mut cache = common::new_cache(&model, n_ctx, o.kv);
    let kv = common::kv_name(cache.kv_type());
    eprintln!(
        "eval kld: {} vs {}, {n_chunk} chunks of {n_ctx} ({nrec} scored each), numerics {}, kv {kv}, {} threads",
        common::file_name(model_path),
        common::file_name(&o.base),
        o.numerics.name(),
        o.threads.unwrap_or_else(common::default_threads),
    );
    let mut acc = KldAcc::default();
    let mut recs = Vec::new();
    let t_all = Instant::now();
    for c in 0..n_chunk {
        let t0 = Instant::now();
        let mut toks: Vec<u32> = h.chunk(c).iter().map(|&t| t as u32).collect();
        if add_bos && let Some(b) = bos {
            toks[0] = b;
        }
        cache.clear();
        model.forward(&mut cache, &toks[..first], LogitsAt::None, None)?;
        let logits = if o.stepwise {
            let mut all = Vec::with_capacity((toks.len() - first) * vocab);
            for t in &toks[first..] {
                all.extend_from_slice(&model.forward(
                    &mut cache,
                    std::slice::from_ref(t),
                    LogitsAt::Last,
                    None,
                )?);
            }
            all
        } else {
            model.forward(&mut cache, &toks[first..], LogitsAt::All, None)?
        };
        read_records(&mut r, vocab, nrec, &mut recs)
            .map_err(|e| format!("{}: chunk {c}: {e}", o.base.display()))?;
        for i in 0..nrec {
            let l = &logits[i * vocab..(i + 1) * vocab];
            // The token that follows position `first + i` (never the BOS slot).
            let next = h.chunk(c)[first + i + 1] as usize;
            acc.add(l, &recs[i * rl..(i + 1) * rl], next);
            if writer.is_some() {
                encode_record(l, next, &mut out_recs[i * rl..(i + 1) * rl]);
            }
        }
        if let Some(w) = writer.as_mut() {
            write_records(w, &out_recs)?;
        }
        eprintln!(
            "chunk {}/{n_chunk}: {:.1} s; so far PPL {:.4}, mean KLD {:.6}, same top {:.3} %",
            c + 1,
            t0.elapsed().as_secs_f64(),
            acc.mean_nll().exp(),
            acc.mean_kld(),
            100.0 * acc.same_top(),
        );
    }
    if let Some(mut w) = writer {
        w.flush()?;
    }
    let seconds = t_all.elapsed().as_secs_f64();
    let s = acc
        .summary()
        .ok_or("fewer than 100 scored tokens: llama-perplexity reports no statistics")?;
    print!("{}", s.text());
    if let Some(p) = &o.json {
        let doc = json!({
            "tool": "pinfer eval kld",
            "version": env!("CARGO_PKG_VERSION"),
            "isa": pinfer_kernels::active_isa().to_string(),
            "model": common::file_name(model_path),
            "base": common::file_name(&o.base),
            "numerics": o.numerics.name(),
            "kv": kv,
            "threads": o.threads.unwrap_or_else(common::default_threads),
            "n_ctx": n_ctx,
            "chunks": n_chunk,
            "seconds": seconds,
            "summary": s,
        });
        fs::write(p, serde_json::to_string_pretty(&doc)? + "\n")?;
    }
    Ok(())
}
