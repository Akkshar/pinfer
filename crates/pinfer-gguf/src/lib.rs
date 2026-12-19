//! GGUF v3 parser (mmap, bounds-checked) and block formats. Milestone M2.
//!
//! * [`Gguf::parse`] reads the header, metadata and tensor table of a byte
//!   slice. Every offset, count and size is checked against the bytes that
//!   remain; hostile input gives an [`Error`], never a panic (fuzzed by
//!   `fuzz/fuzz_targets/gguf_parse.rs`).
//! * [`GgufFile`] maps a file and hands out tensor bytes.
//! * [`dequantize`] widens F32/F16/BF16/Q8_0/Q4_0 data to f32.
//! * [`GgufBuilder`] writes small files for tests and fuzz seeds.

mod error;
mod file;
mod parse;
mod quant;
mod types;
mod value;
mod writer;

pub use error::{Error, Result};
pub use file::GgufFile;
pub use parse::{DEFAULT_ALIGNMENT, Gguf, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, TensorInfo, VERSION};
pub use quant::{
    Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, bf16_to_f32, dequantize, dequantize_block_q4_0,
    dequantize_block_q8_0,
};
pub use types::{ALL_GGML_TYPES, GgmlType, ValueType};
pub use value::{Array, MetaEntry, Metadata, Value};
pub use writer::GgufBuilder;

#[cfg(test)]
mod tests;
