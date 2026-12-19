//! Architecture configs, weights, KV cache and the scalar f32 reference
//! forward pass. Milestone M3 (repack, quantised kernels and the profiler
//! follow in M5-M7).
//!
//! * [`ModelConfig`] is read from GGUF metadata (`qwen3`, `llama`).
//! * [`Model`] maps the weights without copying and runs
//!   [`Model::forward`] in f32 with a [`KvCache`].
//! * [`greedy_continue`], [`argmax`] and [`top_k`] drive the golden checks.
//! * [`npy`] reads and writes the `.npy` files of the golden harness.
//!
//! The pass is the correctness reference: plain loops, fixed evaluation
//! order, checked against Hugging Face fp32 by `harness/compare.py`.

mod cache;
mod config;
mod error;
mod forward;
mod generate;
pub mod npy;
pub mod ops;
mod par;
mod weights;

pub use cache::KvCache;
pub use config::{Arch, ModelConfig, RopeKind};
pub use error::{Error, Result};
pub use forward::{LogitsAt, Taps};
pub use generate::{Step, argmax, greedy_continue, top_k};
pub use weights::Model;

#[cfg(test)]
mod tests;
