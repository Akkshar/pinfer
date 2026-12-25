//! Pieces shared by the subcommands that run a model.

use std::path::Path;

use clap::ValueEnum;
use pinfer_model::{Blocking, Fusions, GemmCfg, KvType, Mempolicy, Model, Numerics};

pub type BoxError = Box<dyn std::error::Error>;

/// `--numerics`: which arithmetic the forward pass uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum NumericsArg {
    /// llama.cpp-like: Q8_0 activations and integer block dots for Q8_0/Q4_0
    /// weights, f16 KV cache.
    Quant,
    /// The f32 reference of the golden tests: dequantised weights, f32
    /// activations and KV cache.
    Ref,
}

impl NumericsArg {
    pub fn name(self) -> &'static str {
        match self {
            NumericsArg::Quant => "quant",
            NumericsArg::Ref => "ref",
        }
    }
}

impl From<NumericsArg> for Numerics {
    fn from(n: NumericsArg) -> Numerics {
        match n {
            NumericsArg::Quant => Numerics::Quant,
            NumericsArg::Ref => Numerics::Reference,
        }
    }
}

/// `--kv`: element type of the KV cache (default: what `--numerics` implies,
/// f16 for quant and f32 for ref).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum KvArg {
    F16,
    F32,
}

impl From<KvArg> for KvType {
    fn from(k: KvArg) -> KvType {
        match k {
            KvArg::F16 => KvType::F16,
            KvArg::F32 => KvType::F32,
        }
    }
}

/// A cache of `capacity` positions with `kv` elements, or the type the
/// model's numerics imply.
pub fn new_cache(model: &Model, capacity: usize, kv: Option<KvArg>) -> pinfer_model::KvCache {
    match kv {
        Some(k) => model.new_cache_typed(capacity, k.into()),
        None => model.new_cache(capacity),
    }
}

/// The name llama.cpp uses for a cache type.
pub fn kv_name(t: KvType) -> &'static str {
    match t {
        KvType::F16 => "f16",
        KvType::F32 => "f32",
    }
}

/// All the cores the OS reports.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// How the engine holds the weights and places its threads.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct EngineArgs {
    /// Keep Q8_0 weights as stored in the file instead of repacking them into
    /// the kernel's four-row layout (quant numerics only).
    #[arg(long)]
    pub no_repack: bool,
    /// Do not pin the threads to one CPU each (Linux).
    #[arg(long)]
    pub no_pin: bool,
    /// Decode fusions: none, all (the default since M7), or a list of
    /// norm_quant, qkv, gate_up, rope_kv, head. Needs repacked weights (quant
    /// numerics). Every combination gives the same log-probabilities.
    #[arg(long, value_parser = Fusions::parse, default_value = "all")]
    pub fuse: Fusions,
    /// Do not use the decode fast path (single tokens take the general
    /// forward pass, as in M5).
    #[arg(long)]
    pub no_fast: bool,
    /// NUMA memory policy for the loading thread (the weights' pages):
    /// default, interleave, local or preferred=N. Diagnosis hook (Linux).
    #[arg(long, value_parser = Mempolicy::parse)]
    pub mpol: Option<Mempolicy>,
    /// Start worker i of a single-token product i*K pages (16 KiB) into its
    /// slice, wrapping around. Diagnosis hook; the results do not change.
    #[arg(long, default_value_t = 0)]
    pub skew_pages: usize,
    /// Threads of the decode path (single tokens), if they should differ
    /// from the thread count, which then counts the prefill threads (M7).
    /// The results do not change.
    #[arg(long, value_name = "N")]
    pub threads_decode: Option<usize>,
    /// Prefill GEMM micro-tile and cache blocking: GM groups of 4 rows (1-3)
    /// by PN panels of 4 tokens (1-2), NC tokens per L2 chunk, KC blocks of
    /// 32 per K chunk. Default 1,2,128,128. The results do not change.
    #[arg(long, value_parser = parse_blocking, value_name = "GM,PN,NC,KC")]
    pub gemm_blocking: Option<Blocking>,
    /// Prefill GEMM threads as TMxTN (over weight groups x token panels).
    /// Default: all of them over the weight groups.
    #[arg(long, value_parser = parse_grid, value_name = "TMxTN")]
    pub gemm_grid: Option<Grid>,
    /// Products of at least this many tokens use the prefill GEMM (default
    /// 2); 0 turns it off, leaving the GEMV once per token as in M6. The
    /// results do not change.
    #[arg(long, value_name = "N")]
    pub gemm_min_tokens: Option<usize>,
    /// Backing of the repacked weights: `anon` (anonymous memory, the
    /// default) or `file:DIR` (written to a file in DIR, mapped read-only,
    /// the name removed at once). Same bytes and results; separates the
    /// repacked layout from its memory backing (M6 open finding).
    #[arg(long, value_parser = parse_backing, value_name = "anon|file:DIR")]
    pub repack_backing: Option<Backing>,
}

/// `--repack-backing`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backing {
    Anon,
    File(std::path::PathBuf),
}

fn parse_backing(s: &str) -> Result<Backing, String> {
    match s.split_once(':') {
        None if s == "anon" => Ok(Backing::Anon),
        Some(("file", dir)) if !dir.is_empty() => Ok(Backing::File(dir.into())),
        _ => Err(format!("expected anon or file:DIR, got {s:?}")),
    }
}

/// `--gemm-grid`: thread cells over weight groups and token panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid(pub usize, pub usize);

pub(crate) fn parse_blocking(s: &str) -> Result<Blocking, String> {
    let v: Vec<usize> = s
        .split(',')
        .map(|p| p.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|e| format!("{s:?}: {e}"))?;
    let [gm, pn, nc, kc] = v[..] else {
        return Err(format!("{s:?}: want GM,PN,NC,KC"));
    };
    let b = Blocking { gm, pn, nc, kc };
    if !b.valid() {
        return Err(format!(
            "{s:?}: GM must be 1-3, PN 1-2, NC and KC at least 1"
        ));
    }
    Ok(b)
}

pub(crate) fn parse_grid(s: &str) -> Result<Grid, String> {
    let (a, b) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("{s:?}: want TMxTN"))?;
    let (tm, tn) = (
        a.trim()
            .parse::<usize>()
            .map_err(|e| format!("{s:?}: {e}"))?,
        b.trim()
            .parse::<usize>()
            .map_err(|e| format!("{s:?}: {e}"))?,
    );
    if tm == 0 || tn == 0 {
        return Err(format!("{s:?}: both counts must be at least 1"));
    }
    Ok(Grid(tm, tn))
}

impl EngineArgs {
    /// The prefill GEMM settings these options select.
    pub fn gemm(&self) -> GemmCfg {
        GemmCfg {
            min_tokens: self.gemm_min_tokens.unwrap_or(GemmCfg::DEFAULT.min_tokens),
            blocking: self.gemm_blocking.unwrap_or_default(),
            grid: self.gemm_grid.map(|g| (g.0, g.1)),
        }
    }
}

/// Open a model with the given thread count (default: all cores), numerics
/// and engine options.
pub fn load(
    path: &Path,
    threads: Option<usize>,
    numerics: NumericsArg,
    engine: EngineArgs,
) -> Result<Model, BoxError> {
    if let Some(p) = engine.mpol {
        pinfer_model::set_mempolicy(p).map_err(|e| format!("--mpol {p:?}: {e}"))?;
    }
    pinfer_model::set_skew_pages(engine.skew_pages);
    let mut model = Model::open(path)?;
    model.set_numerics(numerics.into());
    if model.numerics() == Numerics::Quant && !engine.no_repack {
        model.repack_with(engine.fuse)?;
        if let Some(Backing::File(dir)) = &engine.repack_backing {
            model
                .move_packed_to_files(dir)
                .map_err(|e| format!("--repack-backing file:{}: {e}", dir.display()))?;
        }
    } else if matches!(engine.repack_backing, Some(Backing::File(_))) {
        return Err("--repack-backing file:DIR needs repacked weights".into());
    }
    model.set_decode_fast(!engine.no_fast);
    model.set_pinning(!engine.no_pin);
    model.set_threads(threads.unwrap_or_else(default_threads));
    model.set_decode_threads(engine.threads_decode);
    model.set_gemm(engine.gemm());
    Ok(model)
}

/// The file name of `path`, for reports.
pub fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// A small seeded generator for benchmark tokens (xorshift64*).
pub struct TokenRng(u64);

impl TokenRng {
    pub fn new(seed: u64) -> TokenRng {
        TokenRng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// A token id in `0..n`.
    pub fn below(&mut self, n: usize) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) % n as u64) as u32
    }
}
