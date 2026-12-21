//! `pinfer gemm`: integer operations per second of the prefill GEMM (M7) on
//! a synthetic repacked matrix, to set against the SDOT peak of the cores.

use std::hint::black_box;
use std::time::{Duration, Instant};

use pinfer_gguf::GgmlType;
use pinfer_model::{Blocking, GemmCfg, SyntheticGemm};
use serde_json::json;

use crate::common::{self, BoxError, Grid, parse_blocking, parse_grid};
use crate::gemv::parse_ty;

#[derive(clap::Args)]
pub struct Args {
    /// Weight type: q8_0 or q4_0.
    #[arg(long, value_parser = parse_ty, default_value = "q8_0")]
    ty: GgmlType,
    /// Matrix rows (a multiple of 4). The default shape is Qwen3-1.7B's
    /// gate (or up) projection.
    #[arg(long, default_value_t = 6144)]
    rows: usize,
    /// Matrix columns (a multiple of 32).
    #[arg(long, default_value_t = 2048)]
    cols: usize,
    /// Input vectors (tokens) per product.
    #[arg(long, default_value_t = 512)]
    tokens: usize,
    /// Tile and blocking GM,PN,NC,KC; repeat the option to sweep several
    /// (default: the engine's default).
    #[arg(long = "blocking", value_parser = parse_blocking, value_name = "GM,PN,NC,KC")]
    blockings: Vec<Blocking>,
    /// Thread grid TMxTN over weight groups x token panels (default: all
    /// threads over the weight groups).
    #[arg(long, value_parser = parse_grid, value_name = "TMxTN")]
    grid: Option<Grid>,
    /// Thread counts, comma separated (default: all cores).
    #[arg(long, short = 't', value_delimiter = ',')]
    threads: Vec<usize>,
    /// Timed repetitions per configuration.
    #[arg(long = "repetitions", short = 'r', default_value_t = 5)]
    reps: usize,
    /// Shortest duration of one repetition, in milliseconds.
    #[arg(long, default_value_t = 1000)]
    ms: u64,
    /// Do not pin the threads to one CPU each (Linux).
    #[arg(long)]
    no_pin: bool,
    /// SDOT peak of one core in GOP/s: 2 SDOT per cycle x 32 operations at
    /// the Pi 5's 2.4 GHz, 153.5 as the M7 brief and METHOD state it.
    #[arg(long, default_value_t = 153.5)]
    peak: f64,
}

pub fn run(a: &Args) -> Result<(), BoxError> {
    if a.reps == 0 {
        return Err("-r must be at least 1".into());
    }
    let mut g = SyntheticGemm::new(a.ty, a.rows, a.cols, a.tokens)?;
    let x: Vec<f32> = (0..a.tokens * a.cols)
        .map(|i| ((i * 7) % 23) as f32 * 0.17 - 1.9)
        .collect();
    let mut out = vec![0f32; a.tokens * a.rows];
    let threads = if a.threads.is_empty() {
        vec![common::default_threads()]
    } else {
        a.threads.clone()
    };
    let blockings = if a.blockings.is_empty() {
        vec![Blocking::DEFAULT]
    } else {
        a.blockings.clone()
    };
    for t in threads {
        g.set_threads(t, !a.no_pin);
        // Quantising the input into panels, timed on its own.
        let q0 = Instant::now();
        g.quantize(black_box(&x));
        let quantize_ms = q0.elapsed().as_secs_f64() * 1e3;
        for &blocking in &blockings {
            g.set_gemm(GemmCfg {
                blocking,
                grid: a.grid.map(|Grid(m, n)| (m, n)),
                ..GemmCfg::DEFAULT
            });
            g.run(&mut out);
            let mut rates = Vec::with_capacity(a.reps);
            for _ in 0..a.reps {
                let start = Instant::now();
                let mut passes = 0u32;
                while passes == 0 || start.elapsed() < Duration::from_millis(a.ms) {
                    g.run(black_box(&mut out));
                    black_box(&out);
                    passes += 1;
                }
                let ops = g.ops() as f64 * f64::from(passes);
                rates.push(ops / start.elapsed().as_secs_f64() / 1e9);
            }
            let mean = rates.iter().sum::<f64>() / rates.len() as f64;
            let b = blocking;
            println!(
                "{}",
                json!({
                    "tool": "pinfer gemm",
                    "version": env!("CARGO_PKG_VERSION"),
                    "isa": pinfer_kernels::active_isa().to_string(),
                    "ty": a.ty.to_string(),
                    "rows": a.rows,
                    "cols": a.cols,
                    "tokens": a.tokens,
                    "blocking": format!("{},{},{},{}", b.gm, b.pn, b.nc, b.kc),
                    "grid": a.grid.map(|Grid(m, n)| format!("{m}x{n}")),
                    "n_threads": t,
                    "pinned": !a.no_pin,
                    "weight_bytes": g.weight_bytes(),
                    "ops": g.ops(),
                    "quantize_ms": quantize_ms,
                    "avg_gop_s": mean,
                    "samples_gop_s": rates,
                    "peak_gop_s_per_core": a.peak,
                    "pct_peak": 100.0 * mean / (a.peak * t as f64),
                })
            );
        }
    }
    Ok(())
}
