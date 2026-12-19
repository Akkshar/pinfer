//! Errors. Every failure on hostile input is one of these, never a panic.

use std::fmt;

/// Why a GGUF file could not be parsed or a tensor could not be read.
#[derive(Debug)]
pub enum Error {
    /// The file could not be opened or mapped.
    Io(std::io::Error),
    /// The first four bytes are not `GGUF`.
    BadMagic([u8; 4]),
    /// Only version 3 (little-endian) is supported.
    UnsupportedVersion(u32),
    /// A read ran past the end of the file.
    Truncated { offset: u64, needed: u64 },
    /// A count in the header or an array length cannot fit in the bytes that
    /// remain, so it cannot be genuine.
    CountTooLarge { what: &'static str, count: u64 },
    /// A string is not valid UTF-8.
    InvalidUtf8 { offset: u64 },
    /// An unknown metadata value type tag.
    BadValueType(u32),
    /// A bool byte that is neither 0 nor 1.
    BadBool(u8),
    /// Arrays nested deeper than [`crate::MAX_ARRAY_DEPTH`].
    ArrayTooDeep,
    /// The same metadata key twice.
    DuplicateKey(String),
    /// `general.alignment` is not a nonzero power of two (or not an integer).
    BadAlignment(String),
    /// An unknown ggml tensor type id.
    UnknownTensorType { tensor: String, id: u32 },
    /// A tensor record is inconsistent with the file or the format.
    BadTensor {
        tensor: String,
        reason: &'static str,
    },
    /// The same tensor name twice.
    DuplicateTensor(String),
    /// The tensor data section starts beyond the end of the file.
    DataOutOfBounds { data_offset: u64, file_len: u64 },
    /// A byte slice does not belong to the file the index was built from.
    WrongBuffer { expected: u64, got: u64 },
    /// No tensor with that name.
    NoSuchTensor(String),
    /// Dequantisation of this storage type is not implemented.
    UnsupportedDequant(&'static str),
    /// A dequantisation call got a buffer of the wrong size.
    BadBufferSize { expected: u64, got: u64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::BadMagic(m) => write!(f, "not a GGUF file (magic {m:02x?})"),
            Error::UnsupportedVersion(v) => {
                write!(
                    f,
                    "unsupported GGUF version {v} (only version 3, little-endian)"
                )
            }
            Error::Truncated { offset, needed } => {
                write!(f, "file truncated: need {needed} bytes at offset {offset}")
            }
            Error::CountTooLarge { what, count } => {
                write!(f, "{what} count {count} cannot fit in the file")
            }
            Error::InvalidUtf8 { offset } => write!(f, "string at offset {offset} is not UTF-8"),
            Error::BadValueType(t) => write!(f, "unknown metadata value type {t}"),
            Error::BadBool(b) => write!(f, "bool byte {b} is neither 0 nor 1"),
            Error::ArrayTooDeep => write!(f, "arrays nested too deeply"),
            Error::DuplicateKey(k) => write!(f, "duplicate metadata key {k:?}"),
            Error::BadAlignment(why) => write!(f, "bad general.alignment: {why}"),
            Error::UnknownTensorType { tensor, id } => {
                write!(f, "tensor {tensor:?} has unknown ggml type {id}")
            }
            Error::BadTensor { tensor, reason } => write!(f, "tensor {tensor:?}: {reason}"),
            Error::DuplicateTensor(n) => write!(f, "duplicate tensor name {n:?}"),
            Error::DataOutOfBounds {
                data_offset,
                file_len,
            } => write!(
                f,
                "tensor data starts at {data_offset}, beyond the end of the file ({file_len} bytes)"
            ),
            Error::WrongBuffer { expected, got } => {
                write!(f, "buffer is {got} bytes, the parsed file was {expected}")
            }
            Error::NoSuchTensor(n) => write!(f, "no tensor named {n:?}"),
            Error::UnsupportedDequant(t) => write!(f, "dequantisation of {t} is not implemented"),
            Error::BadBufferSize { expected, got } => {
                write!(f, "buffer is {got} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

/// `Result` with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
