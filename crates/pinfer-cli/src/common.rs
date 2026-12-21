//! Pieces shared by the subcommands that run a model.

use std::path::Path;

use clap::ValueEnum;
use pinfer_model::{Fusions, KvType, Mempolicy, Model, Numerics};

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
#[derive(clap::Args, Clone, Copy, Debug, Default)]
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
    }
    model.set_decode_fast(!engine.no_fast);
    model.set_pinning(!engine.no_pin);
    model.set_threads(threads.unwrap_or_else(default_threads));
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
