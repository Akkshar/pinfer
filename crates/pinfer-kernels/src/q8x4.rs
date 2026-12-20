//! Q8_0 weights repacked into groups of four rows, and the matrix-vector
//! kernel over them (milestone M5).
//!
//! A group holds four weight rows, block by block. For each 32-element block:
//!
//! * `quants`, 128 bytes: eight 16-byte vectors; vector `j` holds elements
//!   `4j .. 4j+4` of row 0, then of rows 1, 2 and 3. One load therefore feeds
//!   four rows, and each `sdot` lane is one row;
//! * `scales`, 8 bytes: the four rows' fp16 scales (little-endian), kept in a
//!   separate array so that the quants stay 64-byte aligned.
//!
//! [`gemv`] computes the four rows' dot products with one activation row. Its
//! result is **bit-identical** to [`quant::vec_dot_q8_0_q8_0`] on each
//! unpacked row, on both the NEON and the scalar path: the integer sum per
//! block is exact, and the f32 operations are the same ones in the same order
//! (no fused multiply-add).
//!
//! [`quant::vec_dot_q8_0_q8_0`]: crate::quant::vec_dot_q8_0_q8_0

use half::f16;

use crate::quant::{Q8_0_BYTES, QK};

/// Rows per group.
pub const ROWS: usize = 4;
/// Quant bytes of one block of a group.
pub const QUANT_BYTES: usize = ROWS * QK;
/// Scale bytes of one block of a group.
pub const SCALE_BYTES: usize = ROWS * 2;

/// Interleave up to four stored Q8_0 rows (34-byte blocks) into one group of
/// `blocks = quants.len() / 128` blocks. A missing row (`None`, the ragged end
/// of a matrix) is stored as zeros.
///
/// # Panics
/// If the lengths of the rows, `quants` and `scales` do not agree.
pub fn pack(rows: [Option<&[u8]>; ROWS], quants: &mut [u8], scales: &mut [u8]) {
    let nb = quants.len() / QUANT_BYTES;
    assert!(
        quants.len() == nb * QUANT_BYTES && scales.len() == nb * SCALE_BYTES,
        "q8x4::pack: bad group lengths"
    );
    for (r, row) in rows.into_iter().enumerate() {
        if let Some(row) = row {
            assert_eq!(row.len(), nb * Q8_0_BYTES, "q8x4::pack: bad row length");
        }
        for b in 0..nb {
            let src = row.map(|row| &row[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES]);
            let s = &mut scales[b * SCALE_BYTES + 2 * r..b * SCALE_BYTES + 2 * r + 2];
            match src {
                Some(src) => s.copy_from_slice(&src[..2]),
                None => s.fill(0),
            }
            for j in 0..QK / 4 {
                let at = b * QUANT_BYTES + j * 4 * ROWS + 4 * r;
                let dst = &mut quants[at..at + 4];
                match src {
                    Some(src) => dst.copy_from_slice(&src[2 + 4 * j..6 + 4 * j]),
                    None => dst.fill(0),
                }
            }
        }
    }
}

/// The inverse of [`pack`] for one row: its stored Q8_0 blocks
/// (`34 * blocks` bytes).
///
/// # Panics
/// If `lane >= 4` or the lengths do not agree.
pub fn unpack(quants: &[u8], scales: &[u8], lane: usize, row: &mut [u8]) {
    let nb = quants.len() / QUANT_BYTES;
    assert!(
        lane < ROWS && scales.len() == nb * SCALE_BYTES && row.len() == nb * Q8_0_BYTES,
        "q8x4::unpack: bad lengths"
    );
    for (b, dst) in row.as_chunks_mut::<Q8_0_BYTES>().0.iter_mut().enumerate() {
        dst[..2].copy_from_slice(&scales[b * SCALE_BYTES + 2 * lane..][..2]);
        for j in 0..QK / 4 {
            let at = b * QUANT_BYTES + j * 4 * ROWS + 4 * lane;
            dst[2 + 4 * j..6 + 4 * j].copy_from_slice(&quants[at..at + 4]);
        }
    }
}

fn check(quants: &[u8], scales: &[u8], xd: &[f32], xq: &[i8]) {
    let nb = xd.len();
    assert!(
        quants.len() == nb * QUANT_BYTES && scales.len() == nb * SCALE_BYTES && xq.len() == nb * QK,
        "q8x4::gemv: bad lengths"
    );
}

/// `out[r] = row r of the group · x`, with `x` in Q8_0 (`xd`, `xq` from
/// [`crate::quant::quantize_row_q8_0`]).
///
/// # Panics
/// If the lengths do not agree (`blocks = xd.len()`).
pub fn gemv(quants: &[u8], scales: &[u8], xd: &[f32], xq: &[i8]) -> [f32; ROWS] {
    check(quants, scales, xd, xq);
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only when the CPU has dotprod,
        // and the lengths were just checked.
        return unsafe { neon::gemv(quants, scales, xd, xq) };
    }
    gemv_scalar(quants, scales, xd, xq)
}

/// The scalar reference of [`gemv`].
///
/// # Panics
/// If the lengths do not agree.
pub fn gemv_scalar(quants: &[u8], scales: &[u8], xd: &[f32], xq: &[i8]) -> [f32; ROWS] {
    check(quants, scales, xd, xq);
    let mut out = [0f32; ROWS];
    for (((q, s), &dx), x) in quants
        .as_chunks::<QUANT_BYTES>()
        .0
        .iter()
        .zip(scales.as_chunks::<SCALE_BYTES>().0)
        .zip(xd)
        .zip(xq.as_chunks::<QK>().0)
    {
        for (r, o) in out.iter_mut().enumerate() {
            let mut sumi = 0i32;
            for (j, xs) in x.as_chunks::<4>().0.iter().enumerate() {
                let ws = &q[j * 4 * ROWS + 4 * r..][..4];
                for (&w, &v) in ws.iter().zip(xs) {
                    sumi += i32::from(w as i8) * i32::from(v);
                }
            }
            let dw = f16::from_bits(u16::from_le_bytes([s[2 * r], s[2 * r + 1]])).to_f32();
            *o += sumi as f32 * (dw * dx);
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use super::{QK, QUANT_BYTES, ROWS, SCALE_BYTES};

    /// How far ahead of the current block the weights are prefetched.
    const AHEAD: usize = 512;

    /// # Safety
    /// The CPU must support dotprod, and the lengths must be those checked by
    /// `check`.
    #[target_feature(enable = "neon,dotprod,fp16")]
    pub unsafe fn gemv(quants: &[u8], scales: &[u8], xd: &[f32], xq: &[i8]) -> [f32; ROWS] {
        let nb = xd.len();
        let (qp, sp, xp) = (quants.as_ptr().cast::<i8>(), scales.as_ptr(), xq.as_ptr());
        let mut acc = vdupq_n_f32(0.0);
        for (b, &dx) in xd.iter().enumerate().take(nb) {
            // SAFETY: b < nb, so the 32 activation bytes, the 128 quant bytes
            // and the 8 scale bytes of block `b` are in bounds.
            let (x0, x1, w, s) = unsafe {
                let q = qp.add(b * QUANT_BYTES);
                (
                    vld1q_s8(xp.add(b * QK)),
                    vld1q_s8(xp.add(b * QK + 16)),
                    [
                        vld1q_s8(q),
                        vld1q_s8(q.add(16)),
                        vld1q_s8(q.add(32)),
                        vld1q_s8(q.add(48)),
                        vld1q_s8(q.add(64)),
                        vld1q_s8(q.add(80)),
                        vld1q_s8(q.add(96)),
                        vld1q_s8(q.add(112)),
                    ],
                    vld1_u8(sp.add(b * SCALE_BYTES)),
                )
            };
            // SAFETY: a prefetch is only a hint and cannot fault; the address
            // is computed with wrapping arithmetic.
            unsafe {
                asm!(
                    "prfm pldl1keep, [{p}]",
                    "prfm pldl1keep, [{p}, #64]",
                    p = in(reg) quants.as_ptr().wrapping_add(b * QUANT_BYTES + AHEAD),
                    options(nostack, preserves_flags, readonly)
                );
            }
            // Four accumulators: sdot has latency 2 and throughput 2 on the A76.
            let zero = vdupq_n_s32(0);
            let a0 = vdotq_laneq_s32::<0>(zero, w[0], x0);
            let a1 = vdotq_laneq_s32::<1>(zero, w[1], x0);
            let a2 = vdotq_laneq_s32::<2>(zero, w[2], x0);
            let a3 = vdotq_laneq_s32::<3>(zero, w[3], x0);
            let a0 = vdotq_laneq_s32::<0>(a0, w[4], x1);
            let a1 = vdotq_laneq_s32::<1>(a1, w[5], x1);
            let a2 = vdotq_laneq_s32::<2>(a2, w[6], x1);
            let a3 = vdotq_laneq_s32::<3>(a3, w[7], x1);
            let sum = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
            // Multiply and add separately (not fmla), as the scalar code does.
            let ds = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u8(s)), dx);
            acc = vaddq_f32(acc, vmulq_f32(vcvtq_f32_s32(sum), ds));
        }
        let mut out = [0f32; ROWS];
        // SAFETY: `out` holds four f32.
        unsafe { vst1q_f32(out.as_mut_ptr(), acc) };
        out
    }
}

#[cfg(test)]
mod tests;
