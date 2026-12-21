//! `pinfer run`: generate text from a prompt with the samplers of
//! `pinfer-sample` (llama.cpp's chain and defaults), streaming the output
//! to stdout and the timings to stderr.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pinfer_model::LogitsAt;
use pinfer_sample::{Sampler, SamplerConfig};
use pinfer_tok::Tokenizer;

use crate::common::{self, BoxError, EngineArgs, NumericsArg};

pub struct RunOptions {
    pub prompt: Option<String>,
    pub file: Option<PathBuf>,
    pub n_predict: usize,
    /// Wrap the prompt in the ChatML turn markers of Qwen.
    pub chat: bool,
    pub system: Option<String>,
    pub sampler: SamplerConfig,
    pub ctx: Option<usize>,
    pub threads: Option<usize>,
    pub numerics: NumericsArg,
    pub engine: EngineArgs,
    pub ignore_eos: bool,
    /// Print special tokens' text too.
    pub special: bool,
}

/// Token texts that end a turn, looked up in the vocabulary.
const END_TOKENS: [&str; 3] = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"];

pub fn run(model_path: &Path, o: &RunOptions) -> Result<(), BoxError> {
    let model = common::load(model_path, o.threads, o.numerics, o.engine.clone())?;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let text = match (&o.prompt, &o.file) {
        (Some(p), None) => p.clone(),
        (None, Some(f)) => fs::read_to_string(f)?,
        (None, None) => return Err("give a prompt (-p) or a prompt file (-f)".into()),
        (Some(_), Some(_)) => return Err("-p and -f exclude each other".into()),
    };
    let wrapped = if o.chat {
        for t in ["<|im_start|>", "<|im_end|>"] {
            if tok.find_token(t.as_bytes()).is_none() {
                return Err(format!("--chat: the vocabulary has no {t} token").into());
            }
        }
        let mut s = String::new();
        if let Some(sys) = &o.system {
            s += &format!("<|im_start|>system\n{sys}<|im_end|>\n");
        }
        s + &format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
    } else {
        text.clone()
    };
    let mut ids = Vec::new();
    if tok.add_bos() {
        ids.extend(tok.bos_id());
    }
    ids.extend(tok.encode(&wrapped)?);
    if ids.is_empty() {
        return Err("the prompt is empty".into());
    }
    let capacity = o.ctx.unwrap_or(ids.len() + o.n_predict);
    if capacity < ids.len() + 1 {
        return Err(format!(
            "--ctx {capacity} does not fit the {}-token prompt",
            ids.len()
        )
        .into());
    }
    let mut end: Vec<u32> = END_TOKENS
        .iter()
        .filter_map(|t| tok.find_token(t.as_bytes()))
        .collect();
    end.extend(tok.eos_id());

    let mut sampler = Sampler::new(o.sampler.clone());
    for &t in &ids {
        sampler.accept(t);
    }
    let mut cache = model.new_cache(capacity);
    eprintln!(
        "run: {}, {} prompt tokens, numerics {}, seed {}",
        common::file_name(model_path),
        ids.len(),
        o.numerics.name(),
        o.sampler.seed
    );

    let stdout = io::stdout();
    let mut out = stdout.lock();
    if !o.chat {
        write!(out, "{text}")?;
        out.flush()?;
    }
    let t0 = Instant::now();
    let mut logits = model.forward(&mut cache, &ids, LogitsAt::Last, None)?;
    let prefill = t0.elapsed();

    let mut pending = Vec::new();
    let mut generated = 0;
    let mut decode = Duration::ZERO;
    let mut n_decode = 0;
    let mut stop = "length";
    while generated < o.n_predict {
        let id = sampler.sample(&logits);
        sampler.accept(id);
        generated += 1;
        if !o.ignore_eos && end.contains(&id) {
            stop = "end of turn";
            break;
        }
        pending.extend(tok.decode_bytes(&[id], !o.special)?);
        emit_utf8(&mut pending, &mut out)?;
        out.flush()?;
        if generated == o.n_predict {
            break;
        }
        if cache.len() == capacity {
            stop = "context full";
            break;
        }
        let t = Instant::now();
        logits = model.forward(&mut cache, &[id], LogitsAt::Last, None)?;
        decode += t.elapsed();
        n_decode += 1;
    }
    if !pending.is_empty() {
        write!(out, "{}", String::from_utf8_lossy(&pending))?;
    }
    writeln!(out)?;
    out.flush()?;

    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let tps = |n: usize, d: Duration| n as f64 / d.as_secs_f64().max(1e-9);
    eprintln!(
        "prompt: {} tokens in {:.1} ms ({:.2} t/s)",
        ids.len(),
        ms(prefill),
        tps(ids.len(), prefill)
    );
    eprintln!(
        "decode: {n_decode} tokens in {:.1} ms ({:.2} t/s); {generated} sampled, stop: {stop}",
        ms(decode),
        tps(n_decode, decode)
    );
    Ok(())
}

/// Write the longest valid UTF-8 prefix of `pending` and keep the rest (an
/// incomplete character waits for the next token; invalid bytes become
/// U+FFFD).
fn emit_utf8(pending: &mut Vec<u8>, out: &mut impl Write) -> io::Result<()> {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.write_all(s.as_bytes())?;
                pending.clear();
                return Ok(());
            }
            Err(e) => {
                let valid = e.valid_up_to();
                out.write_all(&pending[..valid])?;
                match e.error_len() {
                    Some(n) => {
                        out.write_all("\u{FFFD}".as_bytes())?;
                        pending.drain(..valid + n);
                    }
                    None => {
                        pending.drain(..valid);
                        return Ok(());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::emit_utf8;

    #[test]
    fn utf8_is_held_back_until_complete() {
        let mut out = Vec::new();
        let mut p = "a€".as_bytes()[..3].to_vec(); // 'a' + 2 of the 3 bytes of '€'
        emit_utf8(&mut p, &mut out).unwrap();
        assert_eq!((out.as_slice(), p.len()), (&b"a"[..], 2));
        p.push(0xac);
        emit_utf8(&mut p, &mut out).unwrap();
        assert_eq!(String::from_utf8(out.clone()).unwrap(), "a€");
        let mut p = vec![b'x', 0xff, b'y'];
        out.clear();
        emit_utf8(&mut p, &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "x\u{FFFD}y");
        assert!(p.is_empty());
    }
}
