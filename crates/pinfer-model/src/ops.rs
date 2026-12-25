//! Scalar f32 building blocks of the reference forward pass.
//!
//! Plain loops with a fixed evaluation order, fused multiply-adds only where
//! written, no fast-math, so a given input gives the same bits on every target
//! (apart from the libm calls `sin` and `cos`, which may differ in the last
//! place between C libraries). `exp` is our own (`pinfer_kernels::vexp`).
//! Reductions that are cheap relative to the
//! matrix products accumulate in f64.

use crate::config::RopeKind;
#[cfg(test)]
pub use pinfer_kernels::vexp::silu;
pub use pinfer_kernels::vexp::{silu_mul, softmax};

/// Dot product with eight independent f32 accumulators and a fixed
/// reduction tree. Accurate enough for the 1e-6 NMSE gate (the error grows
/// like the square root of the length, not linearly) and fast enough to be
/// auto-vectorised.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            acc[i] = x[i].mul_add(y[i], acc[i]);
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ar.iter().zip(br) {
        s = x.mul_add(*y, s);
    }
    s
}

/// RMSNorm as in Hugging Face: `w * (x * rsqrt(mean(x²) + eps))`, with the
/// mean taken in f64.
pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    debug_assert!(out.len() == x.len() && x.len() == w.len());
    let mut ss = 0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let mean = (ss / x.len() as f64) as f32;
    let r = 1.0f32 / (mean + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = g * (v * r);
    }
}

/// [`rmsnorm`] in place.
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    let mut ss = 0f64;
    for &v in x.iter() {
        ss += f64::from(v) * f64::from(v);
    }
    let mean = (ss / x.len() as f64) as f32;
    let r = 1.0f32 / (mean + eps).sqrt();
    for (v, &g) in x.iter_mut().zip(w) {
        *v = g * (*v * r);
    }
}

/// cos/sin tables for a run of consecutive positions.
#[derive(Clone, Debug)]
pub struct RopeTable {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    /// Tables for positions `pos0 .. pos0 + n` and `n_rot` rotated components
    /// (`n_rot / 2` frequencies `theta^(-2i/n_rot)`).
    ///
    /// As in Hugging Face, the inverse frequencies are rounded to f32 and the
    /// angle is the f32 product `position * inv_freq`; cos and sin of that f32
    /// angle are then evaluated accurately and rounded to f32.
    pub fn new(theta: f64, n_rot: usize, pos0: usize, n: usize) -> RopeTable {
        let half = n_rot / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (1.0 / theta.powf(2.0 * i as f64 / n_rot as f64)) as f32)
            .collect();
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        for p in pos0..pos0 + n {
            let pf = p as f32;
            for &f in &inv_freq {
                let angle = f64::from(pf * f);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        RopeTable { half, cos, sin }
    }

    /// cos and sin rows for the `i`-th position of the table.
    pub fn row(&self, i: usize) -> (&[f32], &[f32]) {
        let r = i * self.half..(i + 1) * self.half;
        (&self.cos[r.clone()], &self.sin[r])
    }
}

/// Rotate the first `2 * cos.len()` components of one head vector in place.
pub fn rope(kind: RopeKind, x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    debug_assert!(sin.len() == half && x.len() >= 2 * half);
    match kind {
        RopeKind::Neox => {
            let (lo, hi) = x[..2 * half].split_at_mut(half);
            for i in 0..half {
                let (a, b) = (lo[i], hi[i]);
                lo[i] = a * cos[i] + (-b) * sin[i];
                hi[i] = b * cos[i] + a * sin[i];
            }
        }
        RopeKind::Norm => {
            for i in 0..half {
                let (a, b) = (x[2 * i], x[2 * i + 1]);
                x[2 * i] = a * cos[i] + (-b) * sin[i];
                x[2 * i + 1] = b * cos[i] + a * sin[i];
            }
        }
    }
}
