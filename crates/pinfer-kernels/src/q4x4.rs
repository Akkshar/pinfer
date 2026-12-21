//! Q4_0 weights repacked into groups of four rows, and the matrix-vector
//! kernel over them (milestone M6).
//!
//! A group holds four weight rows, block by block. For each 32-element block:
//!
//! * `quants`, 64 bytes: four 16-byte vectors; vector `k` holds bytes
//!   `4k .. 4k+4` of row 0, then of rows 1, 2 and 3. A stored Q4_0 byte `i`
//!   carries element `i` in its low nibble and element `i + 16` in its high
//!   nibble, so after unpacking, vector `k` of the low halves pairs with
//!   activation lane `k` of elements `0..16`, and of the high halves with
//!   lane `k` of elements `16..32`. Each `sdot` lane is one row;
//! * `scales`, 8 bytes: the four rows' fp16 scales (little-endian), kept in a
//!   separate array so that the quants stay 64-byte aligned.
//!
//! **The offset fold.** Stored nibbles `n` (0..=15) mean `n - 8`. Packing
//! stores `n ^ 8`, which is the same value as a signed 4-bit number. Then
//! `v << 4` (low nibbles) and `v & 0xF0` (high nibbles) are `16 (n - 8)` as
//! `i8`, ready for `sdot`: the offset costs no instruction, and the block sum
//! comes out multiplied by 16, which is exact. The activation scale is
//! divided by 16 for the same reason (`xd16`, see [`scale_act`]); scaling by a
//! power of two commutes with float rounding, so [`gemv`] is **bit-identical**
//! to [`quant::vec_dot_q4_0_q8_0`] on each unpacked row, on both the NEON and
//! the scalar path: an exact i32 sum per block, then
//! `sum += (sumi * dw) * dx` in block order, no fused multiply-add.
//!
//! [`quant::vec_dot_q4_0_q8_0`]: crate::quant::vec_dot_q4_0_q8_0

use half::f16;

use crate::quant::{Q4_0_BYTES, QK};

/// Rows per group.
pub const ROWS: usize = 4;
/// Quant bytes of one block of a group.
pub const QUANT_BYTES: usize = ROWS * QK / 2;
/// Scale bytes of one block of a group.
pub const SCALE_BYTES: usize = ROWS * 2;

/// Interleave up to four stored Q4_0 rows (18-byte blocks) into one group of
/// `blocks = quants.len() / 64` blocks. A missing row (`None`, the ragged end
/// of a matrix) is stored as a zero row (scale 0).
///
/// # Panics
/// If the lengths of the rows, `quants` and `scales` do not agree.
pub fn pack(rows: [Option<&[u8]>; ROWS], quants: &mut [u8], scales: &mut [u8]) {
    let nb = quants.len() / QUANT_BYTES;
    assert!(
        quants.len() == nb * QUANT_BYTES && scales.len() == nb * SCALE_BYTES,
        "q4x4::pack: bad group lengths"
    );
    for (r, row) in rows.into_iter().enumerate() {
        if let Some(row) = row {
            assert_eq!(row.len(), nb * Q4_0_BYTES, "q4x4::pack: bad row length");
        }
        for b in 0..nb {
            let src = row.map(|row| &row[b * Q4_0_BYTES..(b + 1) * Q4_0_BYTES]);
            let s = &mut scales[b * SCALE_BYTES + 2 * r..b * SCALE_BYTES + 2 * r + 2];
            match src {
                Some(src) => s.copy_from_slice(&src[..2]),
                None => s.fill(0),
            }
            for k in 0..QK / 8 {
                let at = b * QUANT_BYTES + k * 4 * ROWS + 4 * r;
                let dst = &mut quants[at..at + 4];
                for (j, d) in dst.iter_mut().enumerate() {
                    *d = src.map_or(0, |src| src[2 + 4 * k + j]) ^ 0x88;
                }
            }
        }
    }
}

/// The inverse of [`pack`] for one row: its stored Q4_0 blocks
/// (`18 * blocks` bytes).
///
/// # Panics
/// If `lane >= 4` or the lengths do not agree.
pub fn unpack(quants: &[u8], scales: &[u8], lane: usize, row: &mut [u8]) {
    let nb = quants.len() / QUANT_BYTES;
    assert!(
        lane < ROWS && scales.len() == nb * SCALE_BYTES && row.len() == nb * Q4_0_BYTES,
        "q4x4::unpack: bad lengths"
    );
    for (b, dst) in row.as_chunks_mut::<Q4_0_BYTES>().0.iter_mut().enumerate() {
        dst[..2].copy_from_slice(&scales[b * SCALE_BYTES + 2 * lane..][..2]);
        for k in 0..QK / 8 {
            let at = b * QUANT_BYTES + k * 4 * ROWS + 4 * lane;
            for j in 0..4 {
                dst[2 + 4 * k + j] = quants[at + j] ^ 0x88;
            }
        }
    }
}

/// The activation scales as [`gemv`] wants them: each divided by 16 (exact).
///
/// # Panics
/// If the lengths differ.
pub fn scale_act(xd: &[f32], xd16: &mut [f32]) {
    assert_eq!(xd.len(), xd16.len(), "q4x4::scale_act: length mismatch");
    for (o, &d) in xd16.iter_mut().zip(xd) {
        *o = d * 0.0625;
    }
}

fn check(quants: &[u8], scales: &[u8], xd16: &[f32], xq: &[i8]) {
    let nb = xd16.len();
    assert!(
        quants.len() == nb * QUANT_BYTES && scales.len() == nb * SCALE_BYTES && xq.len() == nb * QK,
        "q4x4::gemv: bad lengths"
    );
}

/// How many bytes ahead of the current block the weights are prefetched
/// (`PINFER_Q4_AHEAD`, default 512; for tuning on the Pi).
#[cfg(target_arch = "aarch64")]
fn ahead() -> usize {
    use std::sync::OnceLock;
    static AHEAD: OnceLock<usize> = OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("PINFER_Q4_AHEAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512)
    })
}

/// `out[r] = row r of the group · x`, with `x` in Q8_0 (`xd16` from
/// [`scale_act`] applied to the scales of
/// [`crate::quant::quantize_row_q8_0`], and its `xq`).
///
/// # Panics
/// If the lengths do not agree (`blocks = xd16.len()`).
pub fn gemv(quants: &[u8], scales: &[u8], xd16: &[f32], xq: &[i8]) -> [f32; ROWS] {
    check(quants, scales, xd16, xq);
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only when the CPU has dotprod,
        // and the lengths were just checked.
        return unsafe { neon::gemv(quants, scales, xd16, xq, ahead()) };
    }
    gemv_scalar(quants, scales, xd16, xq)
}

/// The scalar reference of [`gemv`].
///
/// # Panics
/// If the lengths do not agree.
pub fn gemv_scalar(quants: &[u8], scales: &[u8], xd16: &[f32], xq: &[i8]) -> [f32; ROWS] {
    check(quants, scales, xd16, xq);
    let mut out = [0f32; ROWS];
    for (((q, s), &dx), x) in quants
        .as_chunks::<QUANT_BYTES>()
        .0
        .iter()
        .zip(scales.as_chunks::<SCALE_BYTES>().0)
        .zip(xd16)
        .zip(xq.as_chunks::<QK>().0)
    {
        for (r, o) in out.iter_mut().enumerate() {
            let mut sumi = 0i32;
            for k in 0..QK / 8 {
                for j in 0..4 {
                    let p = q[k * 4 * ROWS + 4 * r + j];
                    let lo = i32::from((p << 4) as i8);
                    let hi = i32::from((p & 0xf0) as i8);
                    sumi += lo * i32::from(x[4 * k + j]) + hi * i32::from(x[QK / 2 + 4 * k + j]);
                }
            }
            let dw = f16::from_bits(u16::from_le_bytes([s[2 * r], s[2 * r + 1]])).to_f32();
            *o += (sumi as f32 * dw) * dx;
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use super::{QK, QUANT_BYTES, ROWS, SCALE_BYTES};

    /// # Safety
    /// The CPU must support dotprod, and the lengths must be those checked by
    /// `check`.
    #[target_feature(enable = "neon,dotprod,fp16")]
    pub unsafe fn gemv(
        quants: &[u8],
        scales: &[u8],
        xd16: &[f32],
        xq: &[i8],
        ahead: usize,
    ) -> [f32; ROWS] {
        let nb = xd16.len();
        let (qp, sp, xp) = (quants.as_ptr(), scales.as_ptr(), xq.as_ptr());
        let hi_mask = vdupq_n_u8(0xf0);
        let zero = vdupq_n_s32(0);
        let mut acc = vdupq_n_f32(0.0);
        for (b, &dx) in xd16.iter().enumerate().take(nb) {
            // SAFETY: b < nb, so the 32 activation bytes, the 64 quant bytes
            // and the 8 scale bytes of block `b` are in bounds.
            let (x0, x1, w, s) = unsafe {
                let q = qp.add(b * QUANT_BYTES);
                (
                    vld1q_s8(xp.add(b * QK)),
                    vld1q_s8(xp.add(b * QK + 16)),
                    [
                        vld1q_u8(q),
                        vld1q_u8(q.add(16)),
                        vld1q_u8(q.add(32)),
                        vld1q_u8(q.add(48)),
                    ],
                    vld1_u8(sp.add(b * SCALE_BYTES)),
                )
            };
            // SAFETY: a prefetch is only a hint and cannot fault; the address
            // is computed with wrapping arithmetic.
            unsafe {
                asm!(
                    "prfm pldl1keep, [{p}]",
                    p = in(reg) qp.wrapping_add(b * QUANT_BYTES + ahead),
                    options(nostack, preserves_flags, readonly)
                );
            }
            // Low halves pair with elements 0..16, high halves with 16..32.
            let lo = |v: uint8x16_t| vreinterpretq_s8_u8(vshlq_n_u8::<4>(v));
            let hi = |v: uint8x16_t| vreinterpretq_s8_u8(vandq_u8(v, hi_mask));
            let a = vdotq_laneq_s32::<0>(zero, lo(w[0]), x0);
            let c = vdotq_laneq_s32::<0>(zero, hi(w[0]), x1);
            let a = vdotq_laneq_s32::<1>(a, lo(w[1]), x0);
            let c = vdotq_laneq_s32::<1>(c, hi(w[1]), x1);
            let a = vdotq_laneq_s32::<2>(a, lo(w[2]), x0);
            let c = vdotq_laneq_s32::<2>(c, hi(w[2]), x1);
            let a = vdotq_laneq_s32::<3>(a, lo(w[3]), x0);
            let c = vdotq_laneq_s32::<3>(c, hi(w[3]), x1);
            let sum = vaddq_s32(a, c);
            // (sumi16 * dw) * dx16, then add: separate multiplies and an add,
            // not fmla, exactly as the scalar code does.
            let t = vmulq_f32(vcvtq_f32_s32(sum), vcvt_f32_f16(vreinterpret_f16_u8(s)));
            acc = vaddq_f32(acc, vmulq_n_f32(t, dx));
        }
        let mut out = [0f32; ROWS];
        // SAFETY: `out` holds four f32.
        unsafe { vst1q_f32(out.as_mut_ptr(), acc) };
        out
    }
}

#[cfg(test)]
mod tests;
