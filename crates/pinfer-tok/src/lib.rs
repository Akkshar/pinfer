//! Byte-level BPE tokenizer built from GGUF metadata (Qwen2 pre-tokeniser). Milestone M2.
//!
//! * [`Tokenizer::from_gguf`] reads `tokenizer.ggml.tokens`, `.merges` and
//!   `.token_type` from a parsed GGUF; [`Tokenizer::new`] takes the same data
//!   directly (used by the tests and the fuzz targets).
//! * [`Tokenizer::encode`] splits text with the Qwen2 pre-tokeniser regex,
//!   merges each piece by BPE rank, and recognises special tokens such as
//!   `<|im_start|>`. Invalid input gives an [`Error`], never a panic.
//! * No Unicode normalisation is applied (see `docs/`): token ids match
//!   llama.cpp, and match HF `tokenizers` on text that is already in NFC.

mod bpe;
mod bytes;
mod error;
mod pretok;
mod special;
mod tokenizer;

pub use bytes::{BYTE_TO_CHAR, char_to_byte};
pub use error::{Error, Result};
pub use pretok::{PreTokenizer, QWEN2_PATTERN};
pub use tokenizer::{PreKind, SpecialIds, Tokenizer};

#[cfg(test)]
mod tests;
