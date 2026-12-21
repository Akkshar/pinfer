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
use crate::fusion::Fusions;
use crate::packed::{Kind, Packed, Part, ROWS};
use crate::prof::{Prof, ProfReport};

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
    /// Where the matrix starts inside that array, in groups of four rows,
    /// and the distance between its consecutive groups (more than 1 when
    /// groups of other matrices are interleaved with its own).
    pub group0: usize,
    pub gstride: usize,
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
    /// `wq`, `wk` and `wv` are consecutive groups of one packed array.
    pub fused_qkv: bool,
    /// `w_gate` and `w_up` alternate group by group in one packed array.
    pub fused_gate_up: bool,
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
    /// Threads of prefill and of everything but the decode path.
    pub(crate) threads: usize,
    /// Threads of the decode path; `None`: the same as `threads`.
    decode_threads: Option<usize>,
    pin: bool,
    /// Products smaller than this many multiply-adds run on one thread.
    pub(crate) par_min_macs: usize,
    pub(crate) numerics: Numerics,
    pub(crate) fusions: Fusions,
    /// Every matrix is repacked: the decode path can run.
    pub(crate) fast: bool,
    /// Allow the decode path (off only to compare against the general one).
    pub(crate) fast_enabled: bool,
    pub(crate) prof: Prof,
    /// How prefill products use the GEMM (M7).
    pub(crate) gemm: crate::prefill::GemmCfg,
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
    /// not depend on it. Default 1. Also the decode path's count unless
    /// [`Model::set_decode_threads`] gave one.
    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.max(1);
        self.rebuild_pool();
    }

    /// Worker threads of the decode path (single tokens), if they should
    /// differ from [`Model::set_threads`] (M7: prefill scales with the
    /// cores, decode is memory-bound and best at T=2 on the Pi 5). `None`
    /// follows `set_threads`. The results do not depend on it.
    pub fn set_decode_threads(&mut self, n: Option<usize>) {
        self.decode_threads = n.map(|n| n.max(1));
        self.rebuild_pool();
    }

    /// Prefill (general) threads.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Decode-path threads.
    pub fn decode_threads(&self) -> usize {
        self.decode_threads.unwrap_or(self.threads)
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
        // One pool for both phases, sized for the larger; a phase on fewer
        // threads wakes only those, on the last CPUs (see pinfer-pool).
        self.pool = Pool::new(1, false);
        self.pool = Pool::new(self.threads.max(self.decode_threads()), self.pin);
    }

    /// Copy every Q8_0 and Q4_0 matrix into anonymous memory in the
    /// four-row layout its kernel reads. If no matrix is left in the source,
    /// the file mapping (or buffer) is released. Results do not change.
    pub fn repack(&mut self) -> Result<()> {
        self.repack_with(Fusions::NONE)
    }

    /// [`Model::repack`], with the weight layouts the fusions in `f` want:
    /// `qkv` stores Q, K and V as consecutive groups of one array and
    /// `gate_up` interleaves the gate and up groups. A matrix that does not
    /// qualify (other type, not a multiple of four rows) stays as it is.
    /// All fusions are recorded and available to the decode path; those that
    /// need a layout only apply when the layout was made.
    pub fn repack_with(&mut self, f: Fusions) -> Result<()> {
        self.fusions = f;
        let src = self.src.bytes();
        for ly in &mut self.layers {
            if f.qkv && !ly.fused_qkv && fusable(&[&ly.wq, &ly.wk, &ly.wv]) {
                let ms = [&mut ly.wq, &mut ly.wk, &mut ly.wv];
                let parts = ms.each_ref().map(|m| Part {
                    stored: &src[m.start..m.end],
                    rows: m.rows,
                });
                let packed = Packed::build(ms[0].ty, ms[0].row_bytes, &parts, 1)?;
                self.packed.push(packed);
                let idx = self.packed.len() - 1;
                let mut g0 = 0;
                for m in ms {
                    m.packed = Some(idx);
                    m.group0 = g0;
                    g0 += m.rows / ROWS;
                }
                ly.fused_qkv = true;
            }
            if f.gate_up && !ly.fused_gate_up && fusable(&[&ly.w_gate, &ly.w_up]) {
                let ms = [&mut ly.w_gate, &mut ly.w_up];
                let parts = ms.each_ref().map(|m| Part {
                    stored: &src[m.start..m.end],
                    rows: m.rows,
                });
                if ms[0].rows == ms[1].rows {
                    let packed = Packed::build(ms[0].ty, ms[0].row_bytes, &parts, 2)?;
                    self.packed.push(packed);
                    let idx = self.packed.len() - 1;
                    for (i, m) in ms.into_iter().enumerate() {
                        m.packed = Some(idx);
                        m.group0 = i;
                        m.gstride = 2;
                    }
                    ly.fused_gate_up = true;
                }
            }
        }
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
            if Kind::of(m.ty).is_none() {
                all = false;
                continue;
            }
            let stored = &src[m.start..m.end];
            self.packed
                .push(Packed::new(m.ty, stored, m.rows, m.row_bytes)?);
            m.packed = Some(self.packed.len() - 1);
        }
        self.fast = all;
        if all {
            let gguf = self.src.gguf().clone();
            self.src = Source::Mem {
                gguf,
                bytes: Vec::new(),
            };
        }
        Ok(())
    }

    /// Allow (the default) or forbid the decode fast path, to compare it
    /// with the general forward pass.
    pub fn set_decode_fast(&mut self, on: bool) {
        self.fast_enabled = on;
    }

    /// Whether single-token calls take the decode fast path.
    pub fn decode_fast(&self) -> bool {
        self.decode_ok()
    }

    /// Zero the profiler's counters.
    pub fn prof_reset(&self) {
        self.prof.reset();
    }

    /// What the profiler timed since the last reset; `None` unless built
    /// with the `prof` feature.
    pub fn prof_report(&self) -> Option<ProfReport> {
        self.prof.report()
    }

    /// The fusions recorded by [`Model::repack_with`].
    pub fn fusions(&self) -> Fusions {
        self.fusions
    }

    /// Matrices held in repacked form.
    pub fn repacked_matrices(&self) -> usize {
        self.packed.len()
    }

    /// Move the repacked weights from anonymous memory into files in `dir`
    /// and map those read-only instead (the `--repack-backing` hook, M7).
    /// The bytes, and so the results, do not change; only the backing
    /// does (page-cache pages instead of anonymous ones). Each file is
    /// removed as soon as it is mapped.
    pub fn move_packed_to_files(&mut self, dir: &std::path::Path) -> Result<()> {
        for (i, p) in self.packed.iter_mut().enumerate() {
            p.move_to_file(dir, i)?;
        }
        Ok(())
    }

    /// Repacked matrices whose weights are file-backed.
    pub fn file_backed_matrices(&self) -> usize {
        self.packed.iter().filter(|p| p.file_backed()).count()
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
            decode_threads: None,
            pin: false,
            par_min_macs: crate::forward::PAR_MIN_MACS,
            numerics: Numerics::Reference,
            fusions: Fusions::NONE,
            fast: false,
            fast_enabled: true,
            prof: Prof::new(0),
            gemm: crate::prefill::GemmCfg::DEFAULT,
            cfg,
            src,
        };
        let c = m.cfg.clone();
        m.prof = Prof::new(c.n_layers);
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
                fused_qkv: false,
                fused_gate_up: false,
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
            group0: 0,
            gstride: 1,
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
            Some(i) => Rows::Packed(&self.packed[i], m.group0, m.gstride),
            None => Rows::Stored(self.mat_bytes(m)),
        }
    }
}

/// The rows of a matrix, in either layout.
#[derive(Clone, Copy)]
pub(crate) enum Rows<'a> {
    Stored(&'a [u8]),
    /// The array, the matrix's first group and the distance between groups.
    Packed(&'a Packed, usize, usize),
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
            Rows::Packed(p, g0, stride) => {
                p.row_in(r, g0, stride, buf);
                buf
            }
        }
    }
}

/// Whether these not yet repacked matrices can share one packed array: the
/// same repackable type and row length, and whole groups of rows.
fn fusable(ms: &[&Mat]) -> bool {
    ms.iter().all(|m| {
        m.packed.is_none()
            && Kind::of(m.ty).is_some()
            && m.ty == ms[0].ty
            && m.row_bytes == ms[0].row_bytes
            && m.rows.is_multiple_of(ROWS)
    })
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
        group0: 0,
        gstride: 1,
    }
}
