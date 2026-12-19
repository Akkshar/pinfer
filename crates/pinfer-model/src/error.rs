//! Errors of the model crate.

use std::fmt;

/// Why a model could not be loaded or run.
#[derive(Debug)]
pub enum Error {
    /// The GGUF layer failed (I/O, parse, dequantisation).
    Gguf(pinfer_gguf::Error),
    /// `general.architecture` names an architecture this crate does not run.
    UnsupportedArch(String),
    /// A metadata key the architecture needs is absent or has the wrong type.
    MissingKey(String),
    /// The metadata is present but inconsistent or unsupported.
    BadConfig(String),
    /// A tensor the architecture needs is absent.
    MissingTensor(String),
    /// A tensor has the wrong shape or storage type.
    BadTensor { name: String, reason: String },
    /// A token id is not in the vocabulary.
    TokenOutOfRange { token: u32, vocab: usize },
    /// `forward` was called with no tokens.
    EmptyInput,
    /// The KV cache cannot hold the requested positions.
    ContextFull { needed: usize, capacity: usize },
    /// The logits contain NaN or infinity.
    NonFinite { position: usize },
    /// A `.npy` file is malformed or has an unsupported layout.
    Npy(String),
    /// An I/O failure outside the GGUF layer.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Gguf(e) => write!(f, "{e}"),
            Error::UnsupportedArch(a) => {
                write!(
                    f,
                    "unsupported architecture {a:?} (supported: qwen3, llama)"
                )
            }
            Error::MissingKey(k) => {
                write!(f, "metadata key {k:?} is missing or has the wrong type")
            }
            Error::BadConfig(why) => write!(f, "bad model config: {why}"),
            Error::MissingTensor(n) => write!(f, "tensor {n:?} is missing"),
            Error::BadTensor { name, reason } => write!(f, "tensor {name:?}: {reason}"),
            Error::TokenOutOfRange { token, vocab } => {
                write!(f, "token id {token} is outside the vocabulary of {vocab}")
            }
            Error::EmptyInput => write!(f, "no tokens to process"),
            Error::ContextFull { needed, capacity } => write!(
                f,
                "KV cache holds {capacity} positions but {needed} are needed"
            ),
            Error::NonFinite { position } => {
                write!(f, "logits at position {position} contain NaN or infinity")
            }
            Error::Npy(why) => write!(f, "npy: {why}"),
            Error::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Gguf(e) => Some(e),
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<pinfer_gguf::Error> for Error {
    fn from(e: pinfer_gguf::Error) -> Error {
        Error::Gguf(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
