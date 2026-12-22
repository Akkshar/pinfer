//! `pinfer eval ppl`: perplexity of a text file with llama-perplexity's
//! chunking and scoring (llama.cpp b13385, `tools/perplexity/perplexity.cpp`),
//! so the two engines can be compared chunk by chunk (docs/METHOD.md §6.4).
//!
//! The file is tokenised once and cut into chunks of `n_ctx` tokens; the
//! remainder is dropped. Each chunk starts from an empty cache, with its first
//! token replaced by BOS if the vocabulary asks for one. Positions `n_ctx/2`
//! to `n_ctx - 2` are scored, each against the token that follows.
//!
//! Every chunk's sums go to a text file as soon as it is done, at full
//! precision, so a stopped run resumes where it left off:
//!
//! ```text (tab-separated)
//! # pinfer-ppl 1
//! # {"id":{...},"run":{...}}
//! chunk  tokens  nll_sum  nll2_sum  seconds
//! 0  255  622.4...  ...
//! ```

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pinfer_model::LogitsAt;
use pinfer_tok::Tokenizer;
use serde_json::{Value, json};

use crate::common::{self, BoxError, EngineArgs, NumericsArg};

const MAGIC: &str = "# pinfer-ppl 1";
const COLUMNS: &str = "chunk\ttokens\tnll_sum\tnll2_sum\tseconds";

pub struct PplOptions {
    pub text: PathBuf,
    pub out: PathBuf,
    pub ctx: usize,
    pub chunks: Option<usize>,
    pub threads: Option<usize>,
    pub numerics: NumericsArg,
    pub kv: Option<common::KvArg>,
    pub engine: EngineArgs,
}

/// The ids llama-perplexity gives `text`: `common_tokenize(text, add_special =
/// true, parse_special = false)`.
pub fn llama_tokens(tok: &Tokenizer, text: &str) -> Result<Vec<u32>, BoxError> {
    let mut ids: Vec<u32> = Vec::new();
    if tok.add_bos() {
        ids.push(
            tok.bos_id()
                .ok_or("the tokenizer asks for BOS but has no BOS token")?,
        );
    }
    ids.extend(tok.encode_with(text, false)?);
    Ok(ids)
}

/// One chunk's sums over its scored positions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ChunkNll {
    tokens: usize,
    sum: f64,
    sum2: f64,
    seconds: f64,
}

impl ChunkNll {
    fn row(&self, chunk: usize) -> String {
        // `{}` prints the shortest decimal that parses back to the same f64.
        format!(
            "{chunk}\t{}\t{}\t{}\t{:.3}\n",
            self.tokens, self.sum, self.sum2, self.seconds
        )
    }

    fn parse(line: &str, chunk: usize) -> Option<ChunkNll> {
        let f: Vec<&str> = line.split('\t').collect();
        let [c, tokens, sum, sum2, seconds] = f[..] else {
            return None;
        };
        (c.parse() == Ok(chunk)).then_some(())?;
        Some(ChunkNll {
            tokens: tokens.parse().ok()?,
            sum: sum.parse().ok()?,
            sum2: sum2.parse().ok()?,
            seconds: seconds.parse().ok()?,
        })
    }
}

/// Negative log-likelihood of `tok`, as llama-perplexity's `log_softmax`
/// computes it: f32 `exp` of the shifted logits, summed in f64.
fn nll(logits: &[f32], tok: usize) -> f64 {
    let max = logits[1..].iter().fold(logits[0], |m, &l| m.max(l));
    let mut sum_exp = 0f64;
    for &l in logits {
        sum_exp += f64::from((l - max).exp());
    }
    -(f64::from(logits[tok] - max) - sum_exp.ln())
}

/// Running perplexity and its uncertainty, llama-perplexity's formula.
fn estimate(chunks: &[ChunkNll]) -> (f64, f64) {
    let n = chunks.iter().map(|c| c.tokens).sum::<usize>() as f64;
    let mean = chunks.iter().map(|c| c.sum).sum::<f64>() / n;
    let var = chunks.iter().map(|c| c.sum2).sum::<f64>() / n - mean * mean;
    let ppl = mean.exp();
    (ppl, (var.max(0.0) / (n - 1.0)).sqrt() * ppl)
}

/// FNV-1a over the tokens: enough to notice that a results file belongs to
/// other tokens.
fn fnv(tokens: &[u32]) -> u64 {
    tokens
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// The finished chunks of an earlier run and the length of the part of the
/// file that holds them. A last line cut short by the stop is dropped.
fn finished(text: &str, id: &Value) -> Result<(Vec<ChunkNll>, usize), String> {
    let mut len = 0;
    let mut chunks = Vec::new();
    for (i, line) in text.split_inclusive('\n').enumerate() {
        let Some(l) = line.strip_suffix('\n') else {
            break;
        };
        match i {
            0 if l != MAGIC => return Err("not a pinfer-ppl file".into()),
            1 => {
                let head: Value = l
                    .strip_prefix("# ")
                    .and_then(|j| serde_json::from_str(j).ok())
                    .ok_or("bad header line")?;
                if &head["id"] != id {
                    return Err(format!(
                        "it belongs to another run:\n  file: {}\n  now:  {id}",
                        head["id"]
                    ));
                }
            }
            2 if l != COLUMNS => return Err("bad column line".into()),
            3.. if !l.starts_with('#') => chunks.push(
                ChunkNll::parse(l, chunks.len()).ok_or_else(|| format!("bad line {}", i + 1))?,
            ),
            _ => {}
        }
        len += line.len();
    }
    if text.split_inclusive('\n').take(3).count() < 3 || text.lines().nth(2) != Some(COLUMNS) {
        return Err("the header is incomplete".into());
    }
    Ok((chunks, len))
}

pub fn ppl(model_path: &Path, o: &PplOptions) -> Result<(), BoxError> {
    if o.ctx < 4 {
        return Err("--ctx must be at least 4".into());
    }
    let model = common::load(model_path, o.threads, o.numerics, o.engine.clone())?;
    let vocab = model.config().vocab;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let text = fs::read_to_string(&o.text).map_err(|e| format!("{}: {e}", o.text.display()))?;
    let ids = llama_tokens(&tok, &text)?;
    let n_max = ids.len() / o.ctx;
    // llama-perplexity refuses a text of fewer than two chunks.
    if n_max < 2 {
        return Err(format!(
            "{}: {} tokens, at least {} are needed",
            o.text.display(),
            ids.len(),
            2 * o.ctx
        )
        .into());
    }
    if let Some(bad) = ids.iter().find(|&&t| t as usize >= vocab) {
        return Err(format!("token {bad} is outside the model's vocabulary").into());
    }
    let n_chunk = o.chunks.unwrap_or(n_max).min(n_max);
    if n_chunk == 0 {
        return Err("--chunks 0".into());
    }
    let bos = if tok.add_bos() { tok.bos_id() } else { None };

    let mut cache = common::new_cache(&model, o.ctx, o.kv);
    let kv = common::kv_name(cache.kv_type());
    let threads = o.threads.unwrap_or_else(common::default_threads);
    // What the numbers depend on. The thread count and the blocking are not
    // part of it: the log-probabilities are byte-identical across them.
    let id = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "model": common::file_name(model_path),
        "model_bytes": fs::metadata(model_path)?.len(),
        "text": common::file_name(&o.text),
        "text_bytes": text.len(),
        "text_tokens": ids.len(),
        "tokens_fnv1a": format!("{:016x}", fnv(&ids[..n_max * o.ctx])),
        "n_ctx": o.ctx,
        "chunks_in_text": n_max,
        "numerics": o.numerics.name(),
        "kv": kv,
        "isa": pinfer_kernels::active_isa().to_string(),
    });
    let run = json!({ "threads": threads });

    let mut done = Vec::new();
    let mut out: File;
    if fs::metadata(&o.out).is_ok_and(|m| m.len() > 0) {
        let (chunks, len) = finished(&fs::read_to_string(&o.out)?, &id)
            .map_err(|e| format!("{}: cannot resume: {e}", o.out.display()))?;
        done = chunks;
        out = OpenOptions::new().append(true).open(&o.out)?;
        out.set_len(len as u64)?;
        if done.len() < n_chunk {
            writeln!(out, "# resumed at chunk {} {run}", done.len())?;
        }
        eprintln!("resuming: {} chunks are already done", done.len());
    } else {
        out = File::create(&o.out)?;
        let head = json!({ "id": id, "run": run });
        write!(out, "{MAGIC}\n# {head}\n{COLUMNS}\n")?;
    }
    done.truncate(n_chunk);

    let first = o.ctx / 2;
    let scored = o.ctx - 1 - first;
    eprintln!(
        "eval ppl: {} on {}, {} tokens, {n_chunk} of {n_max} chunks of {} ({scored} scored each), \
         numerics {}, kv {kv}, {threads} threads",
        common::file_name(model_path),
        common::file_name(&o.text),
        ids.len(),
        o.ctx,
        o.numerics.name(),
    );
    for c in done.len()..n_chunk {
        let t0 = Instant::now();
        // The tokens to score against are the text's own, never the BOS.
        let own = &ids[c * o.ctx..(c + 1) * o.ctx];
        let mut toks = own.to_vec();
        if let Some(b) = bos {
            toks[0] = b;
        }
        cache.clear();
        model.forward(&mut cache, &toks[..first], LogitsAt::None, None)?;
        let logits = model.forward(&mut cache, &toks[first..], LogitsAt::All, None)?;
        let mut r = ChunkNll {
            tokens: scored,
            ..ChunkNll::default()
        };
        for i in 0..scored {
            let v = nll(
                &logits[i * vocab..(i + 1) * vocab],
                own[first + i + 1] as usize,
            );
            r.sum += v;
            r.sum2 += v * v;
        }
        r.seconds = t0.elapsed().as_secs_f64();
        out.write_all(r.row(c).as_bytes())?;
        out.sync_data()?;
        done.push(r);
        eprintln!(
            "chunk {}/{n_chunk}: {:.1} s, NLL {:.6}; so far PPL {:.4}",
            c + 1,
            r.seconds,
            r.sum / scored as f64,
            estimate(&done).0,
        );
    }
    let (p, unc) = estimate(&done);
    println!(
        "Final estimate: PPL = {p:.4} +/- {unc:.5} ({} chunks, {} tokens scored)",
        done.len(),
        done.len() * scored
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(rows: &str) -> String {
        format!("{MAGIC}\n# {{\"id\":{{\"n\":1}},\"run\":{{}}}}\n{COLUMNS}\n{rows}")
    }

    fn chunk(k: u32) -> ChunkNll {
        ChunkNll {
            tokens: 255,
            sum: 700.0 / f64::from(k + 3),
            sum2: std::f64::consts::PI * f64::from(k + 1),
            seconds: 1.5,
        }
    }

    #[test]
    fn nll_is_the_log_softmax() {
        let l: Vec<f32> = (0..1000)
            .map(|i| ((i * 7919) % 1000) as f32 / 50.0)
            .collect();
        let max = l.iter().copied().fold(f32::MIN, f32::max);
        let z: f64 = l.iter().map(|&x| f64::from(x - max).exp()).sum();
        for t in [0, 17, 999] {
            let want = z.ln() - f64::from(l[t] - max);
            assert!((nll(&l, t) - want).abs() < 1e-6, "{t}");
        }
        assert!((nll(&[2.5; 64], 3) - 64f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn rows_keep_every_bit() {
        for k in 0..50 {
            let c = chunk(k);
            let row = c.row(k as usize);
            let back = ChunkNll::parse(row.trim_end_matches('\n'), k as usize).unwrap();
            assert_eq!(back.sum.to_bits(), c.sum.to_bits());
            assert_eq!(back.sum2.to_bits(), c.sum2.to_bits());
        }
        assert_eq!(ChunkNll::parse("4\t255\t1\t1\t1", 5), None);
        assert_eq!(ChunkNll::parse("5\t255\t1\t1", 5), None);
    }

    #[test]
    fn a_stopped_run_resumes_after_its_last_whole_line() {
        let id = json!({"n": 1});
        let whole = file(&(chunk(0).row(0) + "# resumed at chunk 1 {}\n" + &chunk(1).row(1)));
        let cut = format!("{whole}2\t255\t12.");
        let (done, len) = finished(&cut, &id).unwrap();
        assert_eq!(done, [chunk(0), chunk(1)]);
        assert_eq!(&cut[..len], whole);
        // Nothing done yet.
        assert_eq!(finished(&file(""), &id).unwrap().0, []);
    }

    #[test]
    fn another_runs_file_is_refused() {
        let f = file(&chunk(0).row(0));
        assert!(finished(&f, &json!({"n": 2})).is_err());
        assert!(finished("something else\n", &json!({"n": 1})).is_err());
        // A gap in the chunks, a damaged line, a cut header.
        let id = json!({"n": 1});
        assert!(finished(&file(&chunk(1).row(1)), &id).is_err());
        assert!(finished(&file("0\t255\tx\t1\t1\n"), &id).is_err());
        assert!(finished(&f[..MAGIC.len() + 9], &id).is_err());
    }

    #[test]
    fn estimate_is_exp_of_the_mean() {
        let c = |sum, sum2| ChunkNll {
            tokens: 10,
            sum,
            sum2,
            seconds: 0.0,
        };
        // 20 tokens with NLL 2 and 4 in turn: mean 3, variance 1.
        let (p, u) = estimate(&[c(30.0, 100.0), c(30.0, 100.0)]);
        assert!((p - 3f64.exp()).abs() < 1e-12);
        assert!((u - 3f64.exp() / 19f64.sqrt()).abs() < 1e-12);
    }
}
