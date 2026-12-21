//! A synthetic repacked matrix, to measure the Q8_0 or Q4_0 kernel's
//! throughput on its own, through the same code and thread pool as the forward pass.

use pinfer_gguf::GgmlType;
use pinfer_kernels::quant::QK;
use pinfer_pool::Pool;

use crate::error::{Error, Result};
use crate::forward::matmul_packed;
use crate::packed::{Kind, Packed};
use crate::weights::Mat;

/// `rows × cols` random Q8_0 weights, repacked, and the threads to multiply
/// them with.
pub struct SyntheticGemv {
    packed: Packed,
    mat: Mat,
    pool: Pool,
}

impl SyntheticGemv {
    /// `ty` must be Q8_0 or Q4_0, `cols` a positive multiple of 32 and
    /// `rows` positive.
    pub fn new(ty: GgmlType, rows: usize, cols: usize) -> Result<SyntheticGemv> {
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
        Ok(SyntheticGemv {
            packed: Packed::new(ty, &stored, rows, row_bytes)?,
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
        matmul_packed(
            &self.packed,
            &self.mat,
            x,
            1,
            y,
            &self.pool,
            self.pool.threads(),
        );
    }
}
