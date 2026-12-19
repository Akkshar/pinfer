//! A GGUF file mapped into memory.

use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;

use crate::error::{Error, Result};
use crate::parse::{Gguf, TensorInfo};
use crate::quant;

/// A GGUF file: the read-only mapping plus the parsed index. Tensor data is
/// read straight from the mapping, 32-byte aligned (page base + aligned
/// offsets) when the file uses the default alignment.
pub struct GgufFile {
    map: Mmap,
    gguf: Gguf,
}

impl GgufFile {
    /// Map `path` and parse it. Everything in the tensor table has been
    /// bounds-checked against the file length when this returns.
    pub fn open(path: impl AsRef<Path>) -> Result<GgufFile> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            // Mapping an empty file is an error on some platforms.
            return Err(Error::Truncated {
                offset: 0,
                needed: 4,
            });
        }
        // SAFETY: the mapping is read-only and private. If another process
        // truncates the file while it is mapped, reads can fault (SIGBUS);
        // model files are not modified while we run, and the Pi-side tools
        // verify their sha256 before use.
        let map = unsafe { Mmap::map(&file)? };
        let gguf = Gguf::parse(&map)?;
        Ok(GgufFile { map, gguf })
    }

    /// The whole file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// The raw bytes of one tensor.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        self.gguf.tensor_data(&self.map, t)
    }

    /// Dequantise a whole tensor into a new vector.
    pub fn tensor_f32(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        let n = usize::try_from(t.n_elements).map_err(|_| Error::BadTensor {
            tensor: t.name.clone(),
            reason: "too many elements for this platform",
        })?;
        let mut out = vec![0f32; n];
        quant::dequantize(t.ty, self.tensor_bytes(t)?, &mut out)?;
        Ok(out)
    }
}

impl Deref for GgufFile {
    type Target = Gguf;

    fn deref(&self) -> &Gguf {
        &self.gguf
    }
}
