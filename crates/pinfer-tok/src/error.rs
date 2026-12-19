//! Errors from building a tokenizer or encoding text.

use std::fmt;

/// Everything that can go wrong. Hostile model files and hostile text give
/// one of these, never a panic.
#[derive(Debug)]
pub enum Error {
    /// The GGUF parser failed.
    Gguf(pinfer_gguf::Error),
    /// A required metadata key is missing.
    MissingKey(&'static str),
    /// A metadata key has the wrong type or an out-of-range value.
    BadMetadata {
        key: &'static str,
        reason: &'static str,
    },
    /// `tokenizer.ggml.model` is not `gpt2` (byte-level BPE).
    UnsupportedModel(String),
    /// `tokenizer.ggml.pre` names a pre-tokeniser pinfer does not implement.
    UnsupportedPre(String),
    /// The vocabulary has more entries than a `u32` can index.
    VocabTooLarge(usize),
    /// A merge rule is malformed or names a token that is not in the vocabulary.
    BadMerge { index: usize, reason: &'static str },
    /// The vocabulary has no token for this single byte.
    MissingByteToken(u8),
    /// The pre-tokeniser regex failed (for example the backtracking limit).
    Regex(String),
    /// A token id outside the vocabulary was passed to `decode`.
    UnknownId(u32),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Gguf(e) => write!(f, "gguf: {e}"),
            Error::MissingKey(k) => write!(f, "missing metadata key {k}"),
            Error::BadMetadata { key, reason } => write!(f, "bad metadata {key}: {reason}"),
            Error::UnsupportedModel(m) => {
                write!(f, "unsupported tokenizer model {m:?} (need \"gpt2\")")
            }
            Error::UnsupportedPre(p) => {
                write!(f, "unsupported pre-tokeniser {p:?} (need \"qwen2\")")
            }
            Error::VocabTooLarge(n) => write!(f, "vocabulary of {n} tokens is too large"),
            Error::BadMerge { index, reason } => write!(f, "merge {index}: {reason}"),
            Error::MissingByteToken(b) => write!(f, "vocabulary has no token for byte {b:#04x}"),
            Error::Regex(e) => write!(f, "pre-tokeniser: {e}"),
            Error::UnknownId(id) => write!(f, "token id {id} is not in the vocabulary"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Gguf(e) => Some(e),
            _ => None,
        }
    }
}

impl From<pinfer_gguf::Error> for Error {
    fn from(e: pinfer_gguf::Error) -> Error {
        Error::Gguf(e)
    }
}
