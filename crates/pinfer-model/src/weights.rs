//! Loading: the tensor table of a GGUF file mapped onto the model's weights.
//!
//! Matrices stay in the file (or the in-memory buffer) in their stored type
//! and are dequantised row by row while multiplying, so a 1.7B BF16 model
//! needs its file size in memory, not four bytes per parameter. Norm weights
//! are small and are widened to f32 once.

use std::path::Path;

use pinfer_gguf::{GgmlType, Gguf, GgufFile, TensorInfo, dequantize};
use pinfer_pool::Pool;

use crate::cache::{KvCache, KvType};
use crate::config::{ModelConfig, shape};
use crate::error::{Error, Result};
use crate::packed::Packed;

/// Where the tensor bytes live.
pub(crate) enum Source {
    File(GgufFile),
    Mem { gguf: Gguf, bytes: Vec<u8> },
}

impl Source {
    pub(crate) fn gguf(&self) -> &Gguf {
        match self {
            Source::File(f) => f,
            Source::Mem { gguf, .. } => gguf,
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Source::File(f) => f.bytes(),
            Source::Mem { bytes, .. } => bytes,
        }
    }
}

/// A weight matrix: `rows` output features, each a row of `cols` inputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mat {
    /// Byte range of the tensor within the source.
    pub start: usize,
    pub end: usize,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    /// Index into [`Model::packed`] once [`Model::repack`] has moved the
    /// matrix out of the source.
    pub packed: Option<usize>,
}

pub(crate) struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Mat,
    pub w_up: Mat,
    pub w_down: Mat,
}

/// How the forward pass does its arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Numerics {
    /// The f32 reference (milestone M3): weights dequantised to f32, f32
    /// activations, f32 KV cache. The golden tests run this.
    #[default]
    Reference,
    /// llama.cpp-like (milestone M4): Q8_0/Q4_0 products quantise the
    /// activations to Q8_0 and use integer block dots; other weight types
    /// use the f32 products; the KV cache is f16.
    Quant,
}

/// A loaded model: configuration plus weights, ready for [`Model::forward`].
pub struct Model {
    pub(crate) src: Source,
    pub(crate) cfg: ModelConfig,
    pub(crate) embd: Mat,
    /// `None` when the head is tied to the embedding.
    pub(crate) output: Option<Mat>,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) packed: Vec<Packed>,
    pub(crate) pool: Pool,
    pub(crate) threads: usize,
    pin: bool,
    /// Products smaller than this many multiply-adds run on one thread.
    pub(crate) par_min_macs: usize,
    pub(crate) numerics: Numerics,
}

impl Model {
    /// Map a GGUF file and load the model.
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        Model::build(Source::File(GgufFile::open(path)?))
    }

    /// Load a model from the bytes of a GGUF file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Model> {
        let gguf = Gguf::parse(&bytes)?;
        Model::build(Source::Mem { gguf, bytes })
    }

    /// Worker threads for the matrix products and attention. The results do
    /// not depend on it. Default 1.
    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.max(1);
        self.rebuild_pool();
    }

    /// Pin the threads (the calling one included) to one CPU each. Linux
    /// only. Default off.
    pub fn set_pinning(&mut self, pin: bool) {
        self.pin = pin;
        self.rebuild_pool();
    }

    pub fn pinning(&self) -> bool {
        self.pin
    }

    /// The CPUs the threads are pinned to, if they are.
    pub fn pinned_cpus(&self) -> Option<&[usize]> {
        self.pool.cpus()
    }

    fn rebuild_pool(&mut self) {
        // Drop the old pool first: that restores the caller's affinity mask,
        // from which the new pool picks its CPUs.
        self.pool = Pool::new(1, false);
        self.pool = Pool::new(self.threads, self.pin);
    }

    /// Copy every Q8_0 matrix into anonymous memory in the four-row layout
    /// the Q8_0 kernel reads. If no matrix is left in the source, the file
    /// mapping (or buffer) is released. Results do not change.
    pub fn repack(&mut self) -> Result<()> {
        let mats = [&mut self.embd]
            .into_iter()
            .chain(self.output.as_mut())
            .chain(self.layers.iter_mut().flat_map(|l| {
                [
                    &mut l.wq,
                    &mut l.wk,
                    &mut l.wv,
                    &mut l.wo,
                    &mut l.w_gate,
                    &mut l.w_up,
                    &mut l.w_down,
                ]
            }));
        let mut all = true;
        for m in mats {
            if m.packed.is_some() {
                continue;
            }
            if m.ty != GgmlType::Q8_0 {
                all = false;
                continue;
            }
            let stored = &self.src.bytes()[m.start..m.end];
            self.packed.push(Packed::new(stored, m.rows, m.row_bytes)?);
            m.packed = Some(self.packed.len() - 1);
        }
        if all {
            let gguf = self.src.gguf().clone();
            self.src = Source::Mem {
                gguf,
                bytes: Vec::new(),
            };
        }
        Ok(())
    }

    /// Matrices held in repacked form.
    pub fn repacked_matrices(&self) -> usize {
        self.packed.len()
    }

    /// Select the arithmetic of the forward pass. Default
    /// [`Numerics::Reference`]. A cache made by [`Model::new_cache`] before
    /// the change keeps its storage type.
    pub fn set_numerics(&mut self, n: Numerics) {
        self.numerics = n;
    }

    pub fn numerics(&self) -> Numerics {
        self.numerics
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// True when the output head reuses the embedding matrix.
    pub fn tied_head(&self) -> bool {
        self.output.is_none()
    }

    /// The parsed GGUF index (metadata, tensor table).
    pub fn gguf(&self) -> &Gguf {
        self.src.gguf()
    }

    /// An empty KV cache for `capacity` positions: f32 in reference
    /// numerics, f16 in quantised numerics.
    pub fn new_cache(&self, capacity: usize) -> KvCache {
        let ty = match self.numerics {
            Numerics::Reference => KvType::F32,
            Numerics::Quant => KvType::F16,
        };
        self.new_cache_typed(capacity, ty)
    }

    /// An empty KV cache of the given storage type.
    pub fn new_cache_typed(&self, capacity: usize, ty: KvType) -> KvCache {
        KvCache::with_type(&self.cfg, capacity, ty)
    }

    fn build(src: Source) -> Result<Model> {
        let cfg = ModelConfig::from_gguf(src.gguf())?;
        let mut m = Model {
            // The matrices are filled in below, once the source can be borrowed.
            embd: placeholder(),
            output: None,
            output_norm: Vec::new(),
            layers: Vec::new(),
            packed: Vec::new(),
            pool: Pool::new(1, false),
            threads: 1,
            pin: false,
            par_min_macs: crate::forward::PAR_MIN_MACS,
            numerics: Numerics::Reference,
            cfg,
            src,
        };
        let c = m.cfg.clone();
        m.embd = m.mat("token_embd.weight", c.n_embd, c.vocab)?;
        m.output = match m.src.gguf().tensor("output.weight") {
            Some(_) => Some(m.mat("output.weight", c.n_embd, c.vocab)?),
            None => None,
        };
        m.output_norm = m.vec("output_norm.weight", c.n_embd)?;
        for i in 0..c.n_layers {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            for bias in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ] {
                if m.src
                    .gguf()
                    .tensor(&format!("blk.{i}.{bias}.bias"))
                    .is_some()
                {
                    return Err(Error::BadConfig(format!(
                        "blk.{i}.{bias}.bias: projection biases are not supported"
                    )));
                }
            }
            let layer = Layer {
                attn_norm: m.vec(&n("attn_norm"), c.n_embd)?,
                wq: m.mat(&n("attn_q"), c.n_embd, c.q_dim())?,
                wk: m.mat(&n("attn_k"), c.n_embd, c.kv_dim())?,
                wv: m.mat(&n("attn_v"), c.n_embd, c.kv_dim())?,
                wo: m.mat(&n("attn_output"), c.q_dim(), c.n_embd)?,
                q_norm: if c.qk_norm {
                    Some(m.vec(&n("attn_q_norm"), c.head_dim)?)
                } else {
                    None
                },
                k_norm: if c.qk_norm {
                    Some(m.vec(&n("attn_k_norm"), c.head_dim)?)
                } else {
                    None
                },
                ffn_norm: m.vec(&n("ffn_norm"), c.n_embd)?,
                w_gate: m.mat(&n("ffn_gate"), c.n_embd, c.n_ff)?,
                w_up: m.mat(&n("ffn_up"), c.n_embd, c.n_ff)?,
                w_down: m.mat(&n("ffn_down"), c.n_ff, c.n_embd)?,
            };
            m.layers.push(layer);
        }
        Ok(m)
    }

    fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.src
            .gguf()
            .tensor(name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    /// A matrix tensor with `cols` inputs and `rows` outputs (ggml dims
    /// `[cols, rows]`).
    fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<Mat> {
        let t = self.tensor(name)?;
        let bad = |reason: String| Error::BadTensor {
            name: name.to_owned(),
            reason,
        };
        if shape(&t.dims) != [cols as u64, rows as u64] {
            return Err(bad(format!(
                "shape {:?}, expected [{cols}, {rows}]",
                t.dims
            )));
        }
        if !t.ty.can_dequantize() {
            return Err(bad(format!("storage type {} is not supported", t.ty)));
        }
        // `tensor_data` has bounds-checked the range, so these cannot overflow.
        let data = self.src.gguf().tensor_data(self.src.bytes(), t)?;
        let start = (self.src.gguf().data_offset + t.offset) as usize;
        let row_bytes =
            t.ty.row_bytes(cols as u64)
                .and_then(|b| usize::try_from(b).ok())
                .ok_or_else(|| bad("row size is not a whole number of blocks".into()))?;
        debug_assert_eq!(data.len(), row_bytes * rows);
        Ok(Mat {
            start,
            end: start + data.len(),
            ty: t.ty,
            rows,
            cols,
            row_bytes,
            packed: None,
        })
    }

    /// A 1-D tensor of `n` floats, widened to f32.
    fn vec(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        if shape(&t.dims) != [n as u64] {
            return Err(Error::BadTensor {
                name: name.to_owned(),
                reason: format!("shape {:?}, expected [{n}]", t.dims),
            });
        }
        let data = self.src.gguf().tensor_data(self.src.bytes(), t)?;
        let mut out = vec![0f32; n];
        dequantize(t.ty, data, &mut out)?;
        Ok(out)
    }

    /// The stored bytes of a matrix that has not been repacked.
    pub(crate) fn mat_bytes(&self, m: &Mat) -> &[u8] {
        debug_assert!(m.packed.is_none());
        &self.src.bytes()[m.start..m.end]
    }

    /// Where the rows of a matrix can be read from.
    pub(crate) fn rows_of(&self, m: &Mat) -> Rows<'_> {
        match m.packed {
            Some(i) => Rows::Packed(&self.packed[i]),
            None => Rows::Stored(self.mat_bytes(m)),
        }
    }
}

/// The rows of a matrix, in either layout.
#[derive(Clone, Copy)]
pub(crate) enum Rows<'a> {
    Stored(&'a [u8]),
    Packed(&'a Packed),
}

impl<'a> Rows<'a> {
    /// Row `r` in its stored form; `buf` (`row_bytes` long) is used when the
    /// matrix is repacked.
    pub(crate) fn get<'b>(self, r: usize, row_bytes: usize, buf: &'b mut [u8]) -> &'b [u8]
    where
        'a: 'b,
    {
        match self {
            Rows::Stored(bytes) => &bytes[r * row_bytes..(r + 1) * row_bytes],
            Rows::Packed(p) => {
                p.row(r, buf);
                buf
            }
        }
    }
}

fn placeholder() -> Mat {
    Mat {
        start: 0,
        end: 0,
        ty: GgmlType::F32,
        rows: 0,
        cols: 0,
        row_bytes: 0,
        packed: None,
    }
}
