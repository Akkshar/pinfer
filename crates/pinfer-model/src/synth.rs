//! A synthetic repacked matrix, to measure the Q8_0 or Q4_0 kernel's
//! throughput on its own, through the same code and thread pool as the forward pass.
//!
//! The layout (repacked or as stored) and the memory backing (anonymous or
//! a file mapping) can be chosen separately (M7, the `gemv --layout/--mem`
//! hook), to tell the layout's effect from the backing's.

use pinfer_gguf::GgmlType;
use pinfer_kernels::quant::QK;
use pinfer_pool::Pool;

use crate::error::{Error, Result};
use crate::forward::{matmul_packed, matmul_q};
use crate::packed::{Backing, Kind, Packed};
use crate::prefill::{GemmCfg, fill_panels_on, gemm_on};
use crate::weights::Mat;
use pinfer_kernels::gemm::Panels;

/// Weight layout of a [`SyntheticGemv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvLayout {
    /// Repacked four-row groups (the decode path since M5).
    Packed,
    /// Rows as stored in GGUF, through the `--no-repack` kernel.
    Stored,
}

/// Memory backing of a [`SyntheticGemv`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GemvMem {
    /// Anonymous memory.
    Anon,
    /// A read-only mapping of a file in this directory (removed once
    /// mapped).
    File(std::path::PathBuf),
}

enum SynthWeights {
    Packed(Packed),
    Stored(Backing),
}

/// `rows × cols` random Q8_0 weights, repacked, and the threads to multiply
/// them with.
pub struct SyntheticGemv {
    weights: SynthWeights,
    mat: Mat,
    pool: Pool,
}

impl SyntheticGemv {
    /// `ty` must be Q8_0 or Q4_0, `cols` a positive multiple of 32 and
    /// `rows` positive.
    pub fn new(ty: GgmlType, rows: usize, cols: usize) -> Result<SyntheticGemv> {
        SyntheticGemv::with(ty, rows, cols, GemvLayout::Packed, &GemvMem::Anon)
    }

    /// [`SyntheticGemv::new`] with the given layout and memory backing.
    pub fn with(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        layout: GemvLayout,
        mem: &GemvMem,
    ) -> Result<SyntheticGemv> {
        let (stored, row_bytes) = synthetic_stored(ty, rows, cols)?;
        let weights = match (layout, mem) {
            (GemvLayout::Packed, mem) => {
                let mut p = Packed::new(ty, &stored, rows, row_bytes)?;
                if let GemvMem::File(dir) = mem {
                    p.move_to_file(dir, 0)?;
                }
                SynthWeights::Packed(p)
            }
            (GemvLayout::Stored, GemvMem::Anon) => {
                SynthWeights::Stored(Backing::anon_copy(&stored)?)
            }
            (GemvLayout::Stored, GemvMem::File(dir)) => {
                SynthWeights::Stored(Backing::file_copy(&stored, dir, "stored")?)
            }
        };
        drop(stored);
        Ok(SyntheticGemv {
            weights,
            mat: Mat {
                start: 0,
                end: 0,
                ty,
                rows,
                cols,
                row_bytes,
                packed: matches!(layout, GemvLayout::Packed).then_some(0),
                group0: 0,
                gstride: 1,
            },
            pool: Pool::new(1, false),
        })
    }

    /// Use `n` threads, pinned or not.
    pub fn set_threads(&mut self, n: usize, pin: bool) {
        // Drop the old pool first, so that its affinity mask is restored.
        self.pool = Pool::new(1, false);
        self.pool = Pool::new(n.max(1), pin);
    }

    /// Weight bytes read by one product.
    pub fn weight_bytes(&self) -> usize {
        self.mat.rows * self.mat.row_bytes
    }

    /// `y = W x`, with `x` quantised to Q8_0 as in the forward pass.
    pub fn run(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!((x.len(), y.len()), (self.mat.cols, self.mat.rows));
        let threads = self.pool.threads();
        match &self.weights {
            SynthWeights::Packed(p) => matmul_packed(p, &self.mat, x, 1, y, &self.pool, threads),
            SynthWeights::Stored(b) => matmul_q(&self.mat, b, x, 1, y, &self.pool, threads),
        }
    }
}

/// A synthetic Q8_0/Q4_0 matrix as stored in GGUF: `(bytes, row_bytes)`.
fn synthetic_stored(ty: GgmlType, rows: usize, cols: usize) -> Result<(Vec<u8>, usize)> {
    let Some(kind) = Kind::of(ty) else {
        return Err(Error::BadConfig(format!(
            "a synthetic matrix is Q8_0 or Q4_0, not {ty}"
        )));
    };
    if rows == 0 || cols == 0 || !cols.is_multiple_of(QK) {
        return Err(Error::BadConfig(format!(
            "a synthetic matrix needs rows > 0 and cols a multiple of {QK}, got {rows} x {cols}"
        )));
    }
    let block_bytes = kind.stored_bytes();
    let row_bytes = cols / QK * block_bytes;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut stored = vec![0u8; rows * row_bytes];
    for block in stored.chunks_exact_mut(block_bytes) {
        // fp16 0x211F is about 0.01, a typical weight scale.
        block[..2].copy_from_slice(&0x211Fu16.to_le_bytes());
        for q in block[2..].as_chunks_mut::<2>().0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            q.copy_from_slice(&state.to_le_bytes()[..2]);
        }
    }
    Ok((stored, row_bytes))
}

/// A synthetic repacked matrix times a batch of tokens on the prefill GEMM
/// (the `pinfer gemm` microbench, M7), through the same driver and thread
/// pool as the forward pass.
pub struct SyntheticGemm {
    packed: Packed,
    mat: Mat,
    pool: Pool,
    cfg: GemmCfg,
    panels: Panels,
}

impl SyntheticGemm {
    /// A `rows x cols` matrix of type `ty` (as for [`SyntheticGemv::new`])
    /// and `tokens` input vectors, quantised into panels.
    pub fn new(ty: GgmlType, rows: usize, cols: usize, tokens: usize) -> Result<SyntheticGemm> {
        if tokens == 0 || !rows.is_multiple_of(crate::packed::ROWS) {
            return Err(Error::BadConfig(format!(
                "a synthetic GEMM needs tokens > 0 and rows a multiple of {}, got {tokens} tokens, {rows} rows",
                crate::packed::ROWS
            )));
        }
        let (stored, row_bytes) = synthetic_stored(ty, rows, cols)?;
        let packed = Packed::new(ty, &stored, rows, row_bytes)?;
        drop(stored);
        let mut g = SyntheticGemm {
            packed,
            mat: Mat {
                start: 0,
                end: 0,
                ty,
                rows,
                cols,
                row_bytes,
                packed: Some(0),
                group0: 0,
                gstride: 1,
            },
            pool: Pool::new(1, false),
            cfg: GemmCfg::DEFAULT,
            panels: Panels::default(),
        };
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 7) % 23) as f32 * 0.17 - 1.9)
            .collect();
        g.quantize(&x);
        Ok(g)
    }

    /// Use `n` threads, pinned or not.
    pub fn set_threads(&mut self, n: usize, pin: bool) {
        // Drop the old pool first, so that its affinity mask is restored.
        self.pool = Pool::new(1, false);
        self.pool = Pool::new(n.max(1), pin);
    }

    /// The tile and blocking (and grid) of the product; `min_tokens` is
    /// not used.
    pub fn set_gemm(&mut self, cfg: GemmCfg) {
        assert!(
            cfg.blocking.valid(),
            "invalid GEMM blocking {:?}",
            cfg.blocking
        );
        self.cfg = cfg;
    }

    /// Quantise `x` (`[tokens][cols]`) into the input panels, on all threads.
    pub fn quantize(&mut self, x: &[f32]) {
        let t = x.len() / self.mat.cols;
        assert_eq!(x.len(), t * self.mat.cols, "quantize: bad input length");
        let threads = self.pool.threads();
        fill_panels_on(&self.pool, threads, x, t, self.mat.cols, &mut self.panels);
    }

    /// Input vectors.
    pub fn tokens(&self) -> usize {
        self.panels.tokens()
    }

    /// Weight bytes of the matrix.
    pub fn weight_bytes(&self) -> usize {
        self.mat.rows * self.mat.row_bytes
    }

    /// Integer operations of one product: `2 * rows * cols * tokens`.
    pub fn ops(&self) -> u64 {
        2 * (self.mat.rows * self.mat.cols * self.tokens()) as u64
    }

    /// `out = W x` (`out`: `[tokens][rows]`) on all threads.
    pub fn run(&self, out: &mut [f32]) {
        let threads = self.pool.threads();
        gemm_on(
            &self.pool,
            threads,
            &self.cfg,
            &self.packed,
            &self.mat,
            &self.panels,
            out,
        );
    }
}
