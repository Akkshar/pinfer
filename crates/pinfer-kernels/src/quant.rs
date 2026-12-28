//! Scalar Q8_0 / Q4_0 kernels with Q8_0 activations, numerically the same
//! scheme as ggml's CPU backend (llama.cpp b13385):
//!
//! * activations are quantised per 32-element block like
//!   `quantize_row_q8_0` on ARM NEON (`ggml-cpu/arch/arm/quants.c`, the
//!   Pi's path): `d = amax / 127`, `id = d != 0 ? 1/d : 0`, `q = round(x * id)`
//!   with ties to even (`vcvtnq_s32_f32`), and the scale stored as fp16
//!   (round to nearest even). ggml's portable reference (`roundf`, ties away
//!   from zero) and its x86 AVX2 path (`id = 127 / amax`) differ from this in
//!   rare last-bit cases;
//! * the block dot products follow ggml's generic code
//!   (`ggml-cpu/quants.c`): an exact i32 sum per block, then
//!   `sumf += sumi * (dw * dx)` for Q8_0 and `sumf += sumi * dw * dx` (left to
//!   right) for Q4_0, accumulated block by block in f32. The last multiply and
//!   the add are fused, as in ggml's NEON code; its generic code rounds twice,
//!   so the two can differ in the last bits.
//!
//! The NEON quantiser (M5) is bit-identical to the scalar one; the packed
//! GEMV of [`crate::q8x4`] is bit-identical to [`vec_dot_q8_0_q8_0`].

use half::f16;

/// Elements per block.
pub const QK: usize = 32;
/// Bytes of a stored Q8_0 block (fp16 scale + 32 × i8).
pub const Q8_0_BYTES: usize = 34;
/// Bytes of a stored Q4_0 block (fp16 scale + 16 bytes of nibbles).
pub const Q4_0_BYTES: usize = 18;

/// Quantise `x` (a multiple of 32 long) to Q8_0 blocks: one scale per block
/// in `d` (the fp16-rounded scale, widened back to f32) and the quants in `q`.
///
/// # Panics
/// If the lengths do not match `x.len() = 32 * d.len() = q.len()`.
pub fn quantize_row_q8_0(x: &[f32], d: &mut [f32], q: &mut [i8]) {
    check_quantize(x, d, q);
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths were just checked.
        return unsafe { neon::quantize_row_q8_0(x, d, q) };
    }
    quantize_row_q8_0_scalar(x, d, q);
}

fn check_quantize(x: &[f32], d: &[f32], q: &[i8]) {
    assert!(
        x.len().is_multiple_of(QK) && d.len() * QK == x.len() && q.len() == x.len(),
        "quantize_row_q8_0: bad lengths"
    );
}

/// The scale of a block with largest magnitude `amax`: the factor for the
/// quants and the fp16-rounded value that is stored.
#[inline]
fn block_scale(amax: f32) -> (f32, f32) {
    let dd = amax / 127.0;
    let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
    (id, f16::from_f32(dd).to_f32())
}

/// The scalar reference of [`quantize_row_q8_0`].
///
/// # Panics
/// If the lengths do not match.
pub fn quantize_row_q8_0_scalar(x: &[f32], d: &mut [f32], q: &mut [i8]) {
    check_quantize(x, d, q);
    for ((xb, db), qb) in x
        .as_chunks::<QK>()
        .0
        .iter()
        .zip(d.iter_mut())
        .zip(q.as_chunks_mut::<QK>().0)
    {
        let amax = xb.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let (id, stored) = block_scale(amax);
        *db = stored;
        for (o, &v) in qb.iter_mut().zip(xb) {
            *o = (v * id).round_ties_even() as i8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{QK, block_scale};

    /// # Safety
    /// The CPU must support NEON, and `x.len() = 32 * d.len() = q.len()`.
    #[target_feature(enable = "neon")]
    pub unsafe fn quantize_row_q8_0(x: &[f32], d: &mut [f32], q: &mut [i8]) {
        for (b, db) in d.iter_mut().enumerate() {
            // SAFETY: b < d.len(), so elements 32b .. 32b+32 of `x` exist.
            let v: [float32x4_t; 8] =
                std::array::from_fn(|i| unsafe { vld1q_f32(x.as_ptr().add(b * QK + 4 * i)) });
            // maxNum, as `f32::max`: NaNs do not take part.
            let m = v
                .iter()
                .fold(vdupq_n_f32(0.0), |m, &v| vmaxnmq_f32(m, vabsq_f32(v)));
            let (id, stored) = block_scale(vmaxnmvq_f32(m));
            *db = stored;
            // Round to nearest even; NaN becomes 0 and the narrowing
            // saturates, as Rust's `as i8` does.
            let i: [int32x4_t; 8] = v.map(|v| vcvtnq_s32_f32(vmulq_n_f32(v, id)));
            for h in 0..2 {
                let n = 4 * h;
                let a = vcombine_s16(vqmovn_s32(i[n]), vqmovn_s32(i[n + 1]));
                let c = vcombine_s16(vqmovn_s32(i[n + 2]), vqmovn_s32(i[n + 3]));
                let bytes = vcombine_s8(vqmovn_s16(a), vqmovn_s16(c));
                // SAFETY: q.len() = 32 * d.len(), so 16 bytes at
                // 32b + 16h are in bounds.
                unsafe { vst1q_s8(q.as_mut_ptr().add(b * QK + 16 * h), bytes) };
            }
        }
    }
}

#[inline]
fn scale(b0: u8, b1: u8) -> f32 {
    f16::from_bits(u16::from_le_bytes([b0, b1])).to_f32()
}

/// Dot product of one stored Q8_0 row (`w`, raw block bytes) with a Q8_0
/// activation row (`xd`, `xq` from [`quantize_row_q8_0`]).
pub fn vec_dot_q8_0_q8_0(w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    let blocks = w.as_chunks::<Q8_0_BYTES>().0;
    debug_assert!(blocks.len() == xd.len() && xq.len() == QK * xd.len());
    let mut sumf = 0f32;
    for ((blk, &dx), qx) in blocks.iter().zip(xd).zip(xq.as_chunks::<QK>().0) {
        let mut sumi = 0i32;
        for (&a, &b) in blk[2..].iter().zip(qx) {
            sumi += i32::from(a as i8) * i32::from(b);
        }
        sumf = (sumi as f32).mul_add(scale(blk[0], blk[1]) * dx, sumf);
    }
    sumf
}

/// Dot product of one stored Q4_0 row with a Q8_0 activation row. Nibble
/// `j` (low) pairs with activation `j`, nibble `j` (high) with `j + 16`.
pub fn vec_dot_q4_0_q8_0(w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    let blocks = w.as_chunks::<Q4_0_BYTES>().0;
    debug_assert!(blocks.len() == xd.len() && xq.len() == QK * xd.len());
    let mut sumf = 0f32;
    for ((blk, &dx), qx) in blocks.iter().zip(xd).zip(xq.as_chunks::<QK>().0) {
        let (mut s0, mut s1) = (0i32, 0i32);
        for (j, &b) in blk[2..].iter().enumerate() {
            s0 += (i32::from(b & 0x0f) - 8) * i32::from(qx[j]);
            s1 += (i32::from(b >> 4) - 8) * i32::from(qx[j + QK / 2]);
        }
        sumf = ((s0 + s1) as f32 * scale(blk[0], blk[1])).mul_add(dx, sumf);
    }
    sumf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn randf(s: &mut u64) -> f32 {
        (xorshift(s) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }

    #[test]
    fn rounds_half_to_even_like_neon() {
        // amax 127 -> d = 1, id = 1: the products are the inputs themselves.
        let mut x = [0f32; 32];
        x[..8].copy_from_slice(&[127.0, 2.5, -2.5, 3.5, 0.5, -0.5, 1.4999, -126.6]);
        let (mut d, mut q) = ([0f32; 1], [0i8; 32]);
        quantize_row_q8_0(&x, &mut d, &mut q);
        assert_eq!(d[0], 1.0);
        assert_eq!(&q[..8], &[127, 2, -2, 4, 0, 0, 1, -127]);
        assert!(q[8..].iter().all(|&v| v == 0));
    }

    #[test]
    fn zero_block_and_fp16_scale() {
        let x = [0f32; 64];
        let (mut d, mut q) = ([1f32; 2], [1i8; 64]);
        quantize_row_q8_0(&x, &mut d, &mut q);
        assert_eq!(d, [0.0, 0.0]);
        assert!(q.iter().all(|&v| v == 0));
        // The stored scale is the fp16 rounding of amax/127; the quants use
        // the unrounded f32 scale, as in ggml.
        let mut x = [0f32; 32];
        x[0] = 1.0;
        x[1] = -0.3;
        quantize_row_q8_0(&x, &mut d[..1], &mut q[..32]);
        assert_eq!(d[0], f16::from_f32(1.0 / 127.0).to_f32());
        assert_eq!(q[0], 127);
        assert_eq!(
            q[1],
            (-0.3f32 * (1.0 / (1.0f32 / 127.0))).round_ties_even() as i8
        );
    }

    /// Stored blocks with random scales and quants, and random activations.
    fn rows(nb: usize, s: &mut u64) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut w8 = Vec::new();
        let mut w4 = Vec::new();
        for _ in 0..nb {
            let d = f16::from_f32(randf(s) * 0.05).to_bits().to_le_bytes();
            w8.extend_from_slice(&d);
            w4.extend_from_slice(&d);
            w8.extend((0..32).map(|_| xorshift(s) as u8));
            w4.extend((0..16).map(|_| xorshift(s) as u8));
        }
        let x: Vec<f32> = (0..nb * QK).map(|_| randf(s) * 3.0).collect();
        (w8, w4, x)
    }

    #[test]
    fn dots_agree_with_dequantised_products() {
        let mut s = 0x1234_5678_9abc_def1;
        for nb in [1, 2, 7, 32] {
            let (w8, w4, x) = rows(nb, &mut s);
            let mut xd = vec![0f32; nb];
            let mut xq = vec![0i8; nb * QK];
            quantize_row_q8_0(&x, &mut xd, &mut xq);
            // f64 reference over the dequantised operands.
            let (mut r8, mut r4) = (0f64, 0f64);
            for b in 0..nb {
                let dx = f64::from(xd[b]);
                let d8 = f64::from(scale(w8[b * 34], w8[b * 34 + 1]));
                let d4 = f64::from(scale(w4[b * 18], w4[b * 18 + 1]));
                for j in 0..32 {
                    let xv = dx * f64::from(xq[b * 32 + j]);
                    r8 += d8 * f64::from(w8[b * 34 + 2 + j] as i8) * xv;
                    let byte = w4[b * 18 + 2 + j % 16];
                    let nib = if j < 16 { byte & 15 } else { byte >> 4 };
                    r4 += d4 * (f64::from(nib) - 8.0) * xv;
                }
            }
            let g8 = f64::from(vec_dot_q8_0_q8_0(&w8, &xd, &xq));
            let g4 = f64::from(vec_dot_q4_0_q8_0(&w4, &xd, &xq));
            assert!(
                (g8 - r8).abs() <= 1e-5 * (1.0 + r8.abs()),
                "q8 nb={nb}: {g8} vs {r8}"
            );
            assert!(
                (g4 - r4).abs() <= 1e-5 * (1.0 + r4.abs()),
                "q4 nb={nb}: {g4} vs {r4}"
            );
        }
    }

    #[test]
    fn integer_part_is_exact() {
        // Scales of 1 make the f32 result the exact integer dot product.
        let one = f16::from_f32(1.0).to_bits().to_le_bytes();
        let mut w8 = one.to_vec();
        w8.extend((0..32).map(|j| (j as i8 - 16) as u8));
        let mut w4 = one.to_vec();
        w4.extend((0..16).map(|j| (j as u8) | ((15 - j as u8) << 4)));
        let xd = [1f32];
        let xq: Vec<i8> = (0..32).map(|j| (j * 3 - 50) as i8).collect();
        let want8: i32 = (0..32).map(|j| (j - 16) * (j * 3 - 50)).sum();
        let want4: i32 = (0..32)
            .map(|j| {
                let nib = if j < 16 { j } else { 15 - (j - 16) };
                (nib - 8) * (j * 3 - 50)
            })
            .sum();
        assert_eq!(vec_dot_q8_0_q8_0(&w8, &xd, &xq), want8 as f32);
        assert_eq!(vec_dot_q4_0_q8_0(&w4, &xd, &xq), want4 as f32);
    }
}
