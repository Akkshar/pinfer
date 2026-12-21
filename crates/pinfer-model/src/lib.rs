//! Architecture configs, weights, KV cache and the scalar forward pass:
//! the f32 reference (milestone M3) and the llama.cpp-like quantised
//! numerics with an f16 KV cache (M4). M5 adds [`Model::repack`], NEON Q8_0
//! kernels and a pinned thread pool; the profiler follows.
//!
//! * [`ModelConfig`] is read from GGUF metadata (`qwen3`, `llama`).
//! * [`Model`] maps the weights without copying (or repacks the Q8_0 ones)
//!   and runs [`Model::forward`] with a [`KvCache`], in the [`Numerics`]
//!   selected.
//! * [`greedy_continue`], [`argmax`] and [`top_k`] drive the golden checks.
//! * [`npy`] reads and writes the `.npy` files of the golden harness.
//!
//! The pass is the correctness reference: plain loops, fixed evaluation
//! order, checked against Hugging Face fp32 by `harness/compare.py`.

mod cache;
mod config;
mod decode;
mod error;
mod forward;
mod fusion;
mod generate;
pub mod npy;
pub mod ops;
mod packed;
mod prefill;
mod prof;
mod synth;
mod weights;

pub use cache::{KvCache, KvType};
pub use config::{Arch, ModelConfig, RopeKind};
pub use error::{Error, Result};
pub use forward::{LogitsAt, Taps, set_skew_pages};
pub use fusion::Fusions;
pub use generate::{Step, argmax, greedy_continue, top_k};
pub use pinfer_kernels::gemm::Blocking;
pub use pinfer_pool::{Mempolicy, set_mempolicy};
pub use prefill::GemmCfg;
pub use prof::{Op, OpRow, ProfReport};
pub use synth::{GemvLayout, GemvMem, SyntheticGemm, SyntheticGemv};
pub use weights::{Model, Numerics};

#[cfg(test)]
mod tests;
