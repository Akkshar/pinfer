//! `pinfer gemv`: weight bytes per second of the Q8_0 or Q4_0 matrix-vector kernel,
//! to set against the memory read bandwidth (`tools/membw`).

use std::hint::black_box;
use std::time::{Duration, Instant};

use pinfer_gguf::GgmlType;
use pinfer_model::{GemvLayout, GemvMem, SyntheticGemv};
use serde_json::json;

use crate::common::{self, BoxError};

#[derive(clap::Args)]
pub struct Args {
    /// Weight type: q8_0 or q4_0.
    #[arg(long, value_parser = parse_ty, default_value = "q8_0")]
    ty: GgmlType,
    /// Matrix rows. The default shape is Qwen3-1.7B's output head.
    #[arg(long, default_value_t = 151_936)]
    rows: usize,
    /// Matrix columns (a multiple of 32).
    #[arg(long, default_value_t = 2048)]
    cols: usize,
    /// Thread counts, comma separated (default: all cores).
    #[arg(long, short = 't', value_delimiter = ',')]
    threads: Vec<usize>,
    /// Timed repetitions per thread count.
    #[arg(long = "repetitions", short = 'r', default_value_t = 5)]
    reps: usize,
    /// Shortest duration of one repetition, in milliseconds.
    #[arg(long, default_value_t = 1000)]
    ms: u64,
    /// Do not pin the threads to one CPU each (Linux).
    #[arg(long)]
    no_pin: bool,
    /// NUMA memory policy for the thread that builds the matrix: default,
    /// interleave, local or preferred=N (Linux).
    #[arg(long, value_parser = pinfer_model::Mempolicy::parse)]
    mpol: Option<pinfer_model::Mempolicy>,
    /// Start worker i i*K pages (16 KiB) into its slice, wrapping around.
    #[arg(long, default_value_t = 0)]
    skew_pages: usize,
    /// Weight layout: packed (repacked four-row groups, the decode path) or
    /// stored (rows as in GGUF, the --no-repack kernel).
    #[arg(long, value_parser = parse_layout, default_value = "packed")]
    layout: GemvLayout,
    /// Memory backing: anon (anonymous memory) or file:DIR (a read-only
    /// mapping of a file written to DIR, removed once mapped).
    #[arg(long, value_parser = parse_mem, default_value = "anon")]
    mem: GemvMem,
}

fn parse_layout(s: &str) -> Result<GemvLayout, String> {
    match s {
        "packed" => Ok(GemvLayout::Packed),
        "stored" => Ok(GemvLayout::Stored),
        other => Err(format!("expected packed or stored, got {other:?}")),
    }
}

fn parse_mem(s: &str) -> Result<GemvMem, String> {
    match s.split_once(':') {
        None if s == "anon" => Ok(GemvMem::Anon),
        Some(("file", dir)) if !dir.is_empty() => Ok(GemvMem::File(dir.into())),
        _ => Err(format!("expected anon or file:DIR, got {s:?}")),
    }
}

pub(crate) fn parse_ty(s: &str) -> Result<GgmlType, String> {
    match s {
        "q8_0" => Ok(GgmlType::Q8_0),
        "q4_0" => Ok(GgmlType::Q4_0),
        other => Err(format!("expected q8_0 or q4_0, got {other:?}")),
    }
}

pub fn run(a: &Args) -> Result<(), BoxError> {
    if a.reps == 0 {
        return Err("-r must be at least 1".into());
    }
    if let Some(p) = a.mpol {
        pinfer_model::set_mempolicy(p).map_err(|e| format!("--mpol {p:?}: {e}"))?;
    }
    pinfer_model::set_skew_pages(a.skew_pages);
    let mut w = SyntheticGemv::with(a.ty, a.rows, a.cols, a.layout, &a.mem)?;
    let x: Vec<f32> = (0..a.cols).map(|i| (i % 17) as f32 * 0.25 - 2.0).collect();
    let mut y = vec![0f32; a.rows];
    let threads = if a.threads.is_empty() {
        vec![common::default_threads()]
    } else {
        a.threads.clone()
    };
    for t in threads {
        w.set_threads(t, !a.no_pin);
        w.run(&x, &mut y);
        let mut rates = Vec::with_capacity(a.reps);
        for _ in 0..a.reps {
            let start = Instant::now();
            let mut passes = 0u32;
            while passes == 0 || start.elapsed() < Duration::from_millis(a.ms) {
                w.run(black_box(&x), &mut y);
                black_box(&y);
                passes += 1;
            }
            let bytes = w.weight_bytes() as f64 * f64::from(passes);
            rates.push(bytes / start.elapsed().as_secs_f64() / 1e9);
        }
        let mean = rates.iter().sum::<f64>() / rates.len() as f64;
        println!(
            "{}",
            json!({
                "tool": "pinfer gemv",
                "version": env!("CARGO_PKG_VERSION"),
                "isa": pinfer_kernels::active_isa().to_string(),
                "ty": a.ty.to_string(),
                "rows": a.rows,
                "cols": a.cols,
                "weight_bytes": w.weight_bytes(),
                "n_threads": t,
                "pinned": !a.no_pin,
                "layout": match a.layout {
                    GemvLayout::Packed => "packed",
                    GemvLayout::Stored => "stored",
                },
                "mem": match &a.mem {
                    GemvMem::Anon => "anon",
                    GemvMem::File(_) => "file",
                },
                "avg_gb_s": mean,
                "samples_gb_s": rates,
            })
        );
    }
    Ok(())
}
