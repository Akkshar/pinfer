//! `pinfer bench`: prompt processing (`ppN`) and generation (`tgN`) speed
//! with llama-bench's definitions (llama.cpp b13385 `tools/llama-bench`):
//!
//! * `ppN`: N random tokens from an empty cache, in batches of `n_batch`
//!   (split into `n_ubatch` pieces), logits for the last token of each batch;
//! * `tgN`: N single-token steps, each on a fresh random token;
//! * `@ dD`: the cache is first filled with a D-token prompt, not timed
//!   (computed once and restored for later repetitions, as llama-bench does);
//! * a warm-up run first (the whole prompt for pp, one token for tg), then
//!   `-r` timed repetitions; t/s is averaged over the repetitions, the
//!   standard deviations are sample deviations.
//!
//! The first token is BOS when the model asks for one. llama-bench draws
//! tokens with `std::rand()`; pinfer uses its own seeded generator, so the
//! ids differ but not their distribution.

use std::path::Path;
use std::time::Instant;

use clap::ValueEnum;
use pinfer_model::{KvCache, LogitsAt, Model};
use pinfer_tok::Tokenizer;
use serde_json::json;

use crate::common::{self, BoxError, EngineArgs, NumericsArg, TokenRng};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Output {
    /// A Markdown table like llama-bench's.
    Md,
    /// One JSON object per test, with llama-bench's field names.
    Jsonl,
}

pub struct BenchOptions {
    pub prompt: Vec<usize>,
    pub n_gen: Vec<usize>,
    pub depth: Vec<usize>,
    pub reps: usize,
    pub threads: Vec<usize>,
    pub numerics: NumericsArg,
    pub engine: EngineArgs,
    pub batch: usize,
    pub ubatch: usize,
    pub seed: u64,
    pub output: Output,
    pub no_warmup: bool,
    /// Each step feeds back the best next token (so the head matters).
    pub greedy: bool,
    /// Print the per-op profile of the decode steps (needs the `prof` build).
    pub prof: bool,
}

struct Test {
    n_prompt: usize,
    n_gen: usize,
    n_depth: usize,
}

impl Test {
    fn name(&self) -> String {
        let base = if self.n_prompt > 0 {
            format!("pp{}", self.n_prompt)
        } else {
            format!("tg{}", self.n_gen)
        };
        if self.n_depth > 0 {
            format!("{base} @ d{}", self.n_depth)
        } else {
            base
        }
    }
}

struct Runner<'a> {
    model: &'a Model,
    vocab: usize,
    bos: Option<u32>,
    batch: usize,
    ubatch: usize,
    rng: TokenRng,
    greedy: bool,
}

impl Runner<'_> {
    fn token(&mut self, first: bool) -> u32 {
        match (first, self.bos) {
            (true, Some(b)) => b,
            _ => self.rng.below(self.vocab),
        }
    }

    /// llama-bench `test_prompt`.
    fn prompt(&mut self, cache: &mut KvCache, n: usize) -> Result<(), BoxError> {
        let mut done = 0;
        while done < n {
            let nb = (n - done).min(self.batch);
            let toks: Vec<u32> = (0..nb).map(|i| self.token(done == 0 && i == 0)).collect();
            let mut u = 0;
            while u < nb {
                let nu = (nb - u).min(self.ubatch);
                let at = if u + nu == nb {
                    LogitsAt::Last
                } else {
                    LogitsAt::None
                };
                self.model.forward(cache, &toks[u..u + nu], at, None)?;
                u += nu;
            }
            done += nb;
        }
        Ok(())
    }

    /// llama-bench `test_gen`.
    fn generate(&mut self, cache: &mut KvCache, n: usize) -> Result<(), BoxError> {
        let mut t = self.token(true);
        for _ in 0..n {
            if self.greedy {
                let top = self.model.forward_topk(cache, &[t], 1)?;
                t = top.first().ok_or("no finite logit")?.0;
            } else {
                self.model.forward(cache, &[t], LogitsAt::Last, None)?;
                t = self.rng.below(self.vocab);
            }
        }
        Ok(())
    }
}

fn avg(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// llama-bench `stdev` (the sample standard deviation).
fn stdev(v: &[f64]) -> f64 {
    if v.len() <= 1 {
        return 0.0;
    }
    let n = v.len() as f64;
    let mean = avg(v);
    let sq: f64 = v.iter().map(|x| x * x).sum();
    (sq / (n - 1.0) - mean * mean * n / (n - 1.0))
        .max(0.0)
        .sqrt()
}

pub fn run(model_path: &Path, o: &BenchOptions) -> Result<(), BoxError> {
    if o.reps == 0 || o.batch == 0 || o.ubatch == 0 {
        return Err("-r, --batch and --ubatch must be at least 1".into());
    }
    let start = Instant::now();
    let mut model = common::load(
        model_path,
        o.threads.first().copied(),
        o.numerics,
        o.engine.clone(),
    )?;
    let load_ms = start.elapsed().as_millis() as u64;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let bos = if tok.add_bos() { tok.bos_id() } else { None };
    let cfg = model.config().clone();
    let (size, params) = model
        .gguf()
        .tensors
        .iter()
        .fold((0u64, 0u64), |(b, n), t| (b + t.n_bytes, n + t.n_elements));
    let ftype = main_type(&model);
    let model_type = format!(
        "{} {:.1}B {ftype}",
        format!("{:?}", cfg.arch).to_lowercase(),
        params as f64 / 1e9
    );
    let kv = common::kv_name(model.new_cache(1).kv_type());
    let mut tests = Vec::new();
    for &d in &o.depth {
        for &p in o.prompt.iter().filter(|&&p| p > 0) {
            tests.push(Test {
                n_prompt: p,
                n_gen: 0,
                n_depth: d,
            });
        }
        for &g in o.n_gen.iter().filter(|&&g| g > 0) {
            tests.push(Test {
                n_prompt: 0,
                n_gen: g,
                n_depth: d,
            });
        }
    }
    if tests.is_empty() {
        return Err("no tests: give -p or -n values above 0".into());
    }
    if o.output == Output::Md {
        println!("| model | size | params | backend | threads | test | t/s |");
        println!("| ----- | ---: | -----: | ------- | ------: | ---: | --: |");
    }
    for &threads in &o.threads {
        model.set_threads(threads);
        let mut depth_state: Option<(usize, KvCache)> = None;
        for t in &tests {
            let mut r = Runner {
                model: &model,
                vocab: cfg.vocab,
                bos,
                batch: o.batch,
                ubatch: o.ubatch,
                rng: TokenRng::new(o.seed),
                greedy: o.greedy,
            };
            let capacity = t.n_depth + t.n_prompt + t.n_gen;
            if !o.no_warmup {
                let mut c = model.new_cache(capacity);
                if t.n_prompt > 0 {
                    r.prompt(&mut c, t.n_prompt)?;
                }
                if t.n_gen > 0 {
                    c.clear();
                    r.generate(&mut c, 1)?;
                }
            }
            let mut samples_ns = Vec::with_capacity(o.reps);
            model.prof_reset();
            for _ in 0..o.reps {
                let mut cache = match &depth_state {
                    _ if t.n_depth == 0 => model.new_cache(capacity),
                    Some((d, c)) if *d == t.n_depth && c.capacity() >= capacity => c.clone(),
                    _ => {
                        let mut c = model.new_cache(capacity);
                        r.prompt(&mut c, t.n_depth)?;
                        depth_state = Some((t.n_depth, c.clone()));
                        c
                    }
                };
                let t0 = Instant::now();
                if t.n_prompt > 0 {
                    r.prompt(&mut cache, t.n_prompt)?;
                }
                if t.n_gen > 0 {
                    r.generate(&mut cache, t.n_gen)?;
                }
                samples_ns.push(t0.elapsed().as_nanos() as f64);
            }
            // A tg test runs on the decode path's threads (M7: they may
            // differ from the prefill threads).
            let test_threads = if t.n_prompt == 0 && model.decode_fast() {
                model.decode_threads()
            } else {
                threads
            };
            if o.prof {
                print_prof(&model, &t.name(), test_threads)?;
            }
            let n_tok = (t.n_prompt + t.n_gen) as f64;
            let samples_ts: Vec<f64> = samples_ns.iter().map(|ns| 1e9 * n_tok / ns).collect();
            match o.output {
                Output::Md => println!(
                    "| {model_type} | {:.2} MiB | {:.2} M | CPU (pinfer {}) | {test_threads} | {} | {:.2} ± {:.2} |",
                    size as f64 / (1u64 << 20) as f64,
                    params as f64 / 1e6,
                    o.numerics.name(),
                    t.name(),
                    avg(&samples_ts),
                    stdev(&samples_ts),
                ),
                Output::Jsonl => println!(
                    "{}",
                    json!({
                        "tool": "pinfer bench",
                        "version": env!("CARGO_PKG_VERSION"),
                        "isa": pinfer_kernels::active_isa().to_string(),
                        "numerics": o.numerics.name(),
                        "model_filename": common::file_name(model_path),
                        "model_type": model_type,
                        "model_size": size,
                        "model_n_params": params,
                        "n_batch": o.batch,
                        "n_ubatch": o.ubatch,
                        "n_threads": test_threads,
                        "n_threads_prefill": threads,
                        "n_threads_decode": model.decode_threads(),
                        "gemm_min_tokens": model.gemm().min_tokens,
                        "gemm_blocking": format!("{},{},{},{}", model.gemm().blocking.gm, model.gemm().blocking.pn, model.gemm().blocking.nc, model.gemm().blocking.kc),
                        "gemm_grid": model.gemm().grid.map(|(a, b)| format!("{a}x{b}")),
                        "repack": model.repacked_matrices() > 0,
                        "repack_backing": if model.file_backed_matrices() > 0 { "file" } else { "anon" },
                        "fuse": model.fusions().to_string(),
                        "mpol": o.engine.mpol.map(|p| format!("{p:?}")),
                        "skew_pages": o.engine.skew_pages,
                        "greedy": o.greedy,
                        "decode_fast": model.decode_fast(),
                        "cpus": model.pinned_cpus(),
                        "load_ms": load_ms,
                        "type_k": kv,
                        "type_v": kv,
                        "n_prompt": t.n_prompt,
                        "n_gen": t.n_gen,
                        "n_depth": t.n_depth,
                        "seed": o.seed,
                        "avg_ns": avg(&samples_ns).round() as u64,
                        "stddev_ns": stdev(&samples_ns).round() as u64,
                        "avg_ts": avg(&samples_ts),
                        "stddev_ts": stdev(&samples_ts),
                        "samples_ns": samples_ns.iter().map(|&v| v as u64).collect::<Vec<_>>(),
                        "samples_ts": samples_ts,
                    })
                ),
            }
        }
    }
    Ok(())
}

/// One JSON line with the per-op, per-layer timers of the decode steps run
/// since the last reset.
fn print_prof(model: &Model, test: &str, threads: usize) -> Result<(), BoxError> {
    let r = model
        .prof_report()
        .ok_or("--prof needs a build with the `prof` feature (cargo build --features prof)")?;
    let ops: Vec<_> = r
        .ops
        .iter()
        .filter(|o| o.calls > 0)
        .map(|o| {
            json!({
                "name": o.name,
                "ticks": o.ticks,
                "calls": o.calls,
                "bytes": o.bytes,
                "ops": o.ops,
                "layer_ticks": o.layer_ticks,
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "tool": "pinfer prof",
            "version": env!("CARGO_PKG_VERSION"),
            "test": test,
            "n_threads": threads,
            "fuse": model.fusions().to_string(),
            "hz": r.hz,
            "tokens": r.tokens,
            "wall_ticks": r.wall_ticks,
            "coverage": r.coverage(),
            "ops": ops,
        })
    );
    Ok(())
}

/// The storage type holding most of the matrix bytes (llama.cpp's "ftype"
/// is close to this for the plain Q8_0/Q4_0/F16 files).
fn main_type(model: &Model) -> String {
    let mut by_type: Vec<(String, u64)> = Vec::new();
    // Matrices: more than one row (llama.cpp files pad dims with 1s).
    for t in model
        .gguf()
        .tensors
        .iter()
        .filter(|t| t.dims.iter().skip(1).any(|&d| d > 1))
    {
        let name = t.ty.to_string();
        match by_type.iter_mut().find(|(n, _)| *n == name) {
            Some((_, b)) => *b += t.n_bytes,
            None => by_type.push((name, t.n_bytes)),
        }
    }
    by_type
        .into_iter()
        .max_by_key(|&(_, b)| b)
        .map_or_else(|| "?".into(), |(n, _)| n)
}

#[cfg(test)]
mod tests {
    use super::stdev;

    #[test]
    fn stdev_is_the_sample_deviation() {
        assert_eq!(stdev(&[5.0]), 0.0);
        let s = stdev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert!((s - (32.0f64 / 7.0).sqrt()).abs() < 1e-12);
    }
}
