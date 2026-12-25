//! The two inner loops of attention over an f16 KV cache: `q · k` and
//! `out += w * v`, widening fp16 on the way.
//!
//! Both are **bit-identical** on the NEON and scalar paths, and equal to the
//! reference pass's `ops::dot` on the widened row: eight independent
//! accumulators, a fixed reduction tree, one fused multiply-add per element.
//!
//! [`widen_f16`], [`dot4`] and [`axpy4`] are the same operations for a tile
//! of queries: a cached row is widened once, then used by four queries (or
//! four value rows by one output) per pass. They give the bits of four
//! single calls.

use half::f16;

/// `a · b`, with `b` holding fp16 bit patterns.
///
/// # Panics
/// If the lengths differ.
pub fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f16: length mismatch");
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths are equal.
        return unsafe { neon::dot_f16(a, b) };
    }
    dot_f16_scalar(a, b)
}

/// The scalar reference of [`dot_f16`].
pub fn dot_f16_scalar(a: &[f32], b: &[u16]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f16: length mismatch");
    let mut acc = [0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            acc[i] = x[i].mul_add(f16::from_bits(y[i]).to_f32(), acc[i]);
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, &y) in ar.iter().zip(br) {
        s = x.mul_add(f16::from_bits(y).to_f32(), s);
    }
    s
}

/// `out[i] += w * v[i]`, with `v` holding fp16 bit patterns.
///
/// # Panics
/// If the lengths differ.
pub fn axpy_f16(out: &mut [f32], w: f32, v: &[u16]) {
    assert_eq!(out.len(), v.len(), "axpy_f16: length mismatch");
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths are equal.
        return unsafe { neon::axpy_f16(out, w, v) };
    }
    axpy_f16_scalar(out, w, v);
}

/// The scalar reference of [`axpy_f16`].
pub fn axpy_f16_scalar(out: &mut [f32], w: f32, v: &[u16]) {
    assert_eq!(out.len(), v.len(), "axpy_f16: length mismatch");
    for (o, &x) in out.iter_mut().zip(v) {
        *o = w.mul_add(f16::from_bits(x).to_f32(), *o);
    }
}

/// `out[i] = v[i]`, with `v` holding fp16 bit patterns.
///
/// # Panics
/// If the lengths differ.
pub fn widen_f16(out: &mut [f32], v: &[u16]) {
    assert_eq!(out.len(), v.len(), "widen_f16: length mismatch");
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths are equal.
        return unsafe { neon::widen_f16(out, v) };
    }
    widen_f16_scalar(out, v);
}

/// The scalar reference of [`widen_f16`].
pub fn widen_f16_scalar(out: &mut [f32], v: &[u16]) {
    assert_eq!(out.len(), v.len(), "widen_f16: length mismatch");
    for (o, &x) in out.iter_mut().zip(v) {
        *o = f16::from_bits(x).to_f32();
    }
}

/// The dots of `b` with the four consecutive rows of `a`, each with the
/// accumulators and the reduction tree of [`dot_f16`].
///
/// # Panics
/// If `a` is not four times as long as `b`.
pub fn dot4(a: &[f32], b: &[f32]) -> [f32; 4] {
    assert_eq!(a.len(), 4 * b.len(), "dot4: length mismatch");
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths match.
        return unsafe { neon::dot4(a, b) };
    }
    dot4_scalar(a, b)
}

/// The scalar reference of [`dot4`].
pub fn dot4_scalar(a: &[f32], b: &[f32]) -> [f32; 4] {
    assert_eq!(a.len(), 4 * b.len(), "dot4: length mismatch");
    let n = b.len();
    std::array::from_fn(|r| {
        let mut acc = [0f32; 8];
        let (ac, ar) = a[r * n..(r + 1) * n].as_chunks::<8>();
        let (bc, br) = b.as_chunks::<8>();
        for (x, y) in ac.iter().zip(bc) {
            for i in 0..8 {
                acc[i] = x[i].mul_add(y[i], acc[i]);
            }
        }
        let mut s =
            ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
        for (x, y) in ar.iter().zip(br) {
            s = x.mul_add(*y, s);
        }
        s
    })
}

/// `out[i] += w[r] * v[r][i]` for the four consecutive rows of `v`, added in
/// row order.
///
/// # Panics
/// If `v` is not four times as long as `out`.
pub fn axpy4(out: &mut [f32], w: [f32; 4], v: &[f32]) {
    assert_eq!(v.len(), 4 * out.len(), "axpy4: length mismatch");
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths match.
        return unsafe { neon::axpy4(out, w, v) };
    }
    axpy4_scalar(out, w, v);
}

/// The scalar reference of [`axpy4`].
pub fn axpy4_scalar(out: &mut [f32], w: [f32; 4], v: &[f32]) {
    assert_eq!(v.len(), 4 * out.len(), "axpy4: length mismatch");
    let n = out.len();
    for (i, o) in out.iter_mut().enumerate() {
        for (r, w) in w.iter().enumerate() {
            *o = w.mul_add(v[r * n + i], *o);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use half::f16;

    /// Eight fp16 values at `p` as two f32 vectors.
    ///
    /// # Safety
    /// `p` must be valid for reads of 8 `u16`.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn widen(p: *const u16) -> (float32x4_t, float32x4_t) {
        // SAFETY: guaranteed by the caller.
        let h = vreinterpretq_f16_u16(unsafe { vld1q_u16(p) });
        (vcvt_f32_f16(vget_low_f16(h)), vcvt_high_f32_f16(h))
    }

    /// # Safety
    /// The CPU must support NEON, and `a.len() == b.len()`.
    #[target_feature(enable = "neon,fp16")]
    pub unsafe fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
        let n = a.len();
        let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n, so all the loads are in bounds.
            let (x0, x1, (y0, y1)) = unsafe {
                (
                    vld1q_f32(a.as_ptr().add(i)),
                    vld1q_f32(a.as_ptr().add(i + 4)),
                    widen(b.as_ptr().add(i)),
                )
            };
            lo = vfmaq_f32(lo, x0, y0);
            hi = vfmaq_f32(hi, x1, y1);
            i += 8;
        }
        // acc[k] + acc[k + 4], then the same tree as the scalar code.
        let t = vaddq_f32(lo, hi);
        let mut s = (vgetq_lane_f32::<0>(t) + vgetq_lane_f32::<1>(t))
            + (vgetq_lane_f32::<2>(t) + vgetq_lane_f32::<3>(t));
        for (x, &y) in a[i..].iter().zip(&b[i..]) {
            s = x.mul_add(f16::from_bits(y).to_f32(), s);
        }
        s
    }

    /// # Safety
    /// The CPU must support NEON, and `out.len() == v.len()`.
    #[target_feature(enable = "neon,fp16")]
    pub unsafe fn axpy_f16(out: &mut [f32], w: f32, v: &[u16]) {
        let n = out.len();
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n, so all the loads and stores are in bounds.
            unsafe {
                let (v0, v1) = widen(v.as_ptr().add(i));
                let p = out.as_mut_ptr().add(i);
                vst1q_f32(p, vfmaq_n_f32(vld1q_f32(p), v0, w));
                let p = p.add(4);
                vst1q_f32(p, vfmaq_n_f32(vld1q_f32(p), v1, w));
            }
            i += 8;
        }
        for (o, &x) in out[i..].iter_mut().zip(&v[i..]) {
            *o = w.mul_add(f16::from_bits(x).to_f32(), *o);
        }
    }

    /// # Safety
    /// The CPU must support NEON, and `out.len() == v.len()`.
    #[target_feature(enable = "neon,fp16")]
    pub unsafe fn widen_f16(out: &mut [f32], v: &[u16]) {
        let n = out.len();
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n, so all the loads and stores are in bounds.
            unsafe {
                let (v0, v1) = widen(v.as_ptr().add(i));
                let p = out.as_mut_ptr().add(i);
                vst1q_f32(p, v0);
                vst1q_f32(p.add(4), v1);
            }
            i += 8;
        }
        for (o, &x) in out[i..].iter_mut().zip(&v[i..]) {
            *o = f16::from_bits(x).to_f32();
        }
    }

    /// # Safety
    /// The CPU must support NEON, and `a.len() == 4 * b.len()`.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot4(a: &[f32], b: &[f32]) -> [f32; 4] {
        let n = b.len();
        let mut lo = [vdupq_n_f32(0.0); 4];
        let mut hi = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n and r < 4, so all the loads are in bounds.
            unsafe {
                let y0 = vld1q_f32(b.as_ptr().add(i));
                let y1 = vld1q_f32(b.as_ptr().add(i + 4));
                for r in 0..4 {
                    let p = a.as_ptr().add(r * n + i);
                    lo[r] = vfmaq_f32(lo[r], vld1q_f32(p), y0);
                    hi[r] = vfmaq_f32(hi[r], vld1q_f32(p.add(4)), y1);
                }
            }
            i += 8;
        }
        let mut s = [0f32; 4];
        for r in 0..4 {
            // The tree of `dot_f16`.
            let t = vaddq_f32(lo[r], hi[r]);
            s[r] = (vgetq_lane_f32::<0>(t) + vgetq_lane_f32::<1>(t))
                + (vgetq_lane_f32::<2>(t) + vgetq_lane_f32::<3>(t));
            for (x, y) in a[r * n + i..(r + 1) * n].iter().zip(&b[i..]) {
                s[r] = x.mul_add(*y, s[r]);
            }
        }
        s
    }

    /// # Safety
    /// The CPU must support NEON, and `v.len() == 4 * out.len()`.
    #[target_feature(enable = "neon")]
    pub unsafe fn axpy4(out: &mut [f32], w: [f32; 4], v: &[f32]) {
        let n = out.len();
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n and r < 4, so all the loads and stores are
            // in bounds.
            unsafe {
                let o = out.as_mut_ptr().add(i);
                let (mut o0, mut o1) = (vld1q_f32(o), vld1q_f32(o.add(4)));
                for (r, &w) in w.iter().enumerate() {
                    let p = v.as_ptr().add(r * n + i);
                    o0 = vfmaq_n_f32(o0, vld1q_f32(p), w);
                    o1 = vfmaq_n_f32(o1, vld1q_f32(p.add(4)), w);
                }
                vst1q_f32(o, o0);
                vst1q_f32(o.add(4), o1);
            }
            i += 8;
        }
        for (i, o) in out.iter_mut().enumerate().skip(i) {
            for (r, w) in w.iter().enumerate() {
                *o = w.mul_add(v[r * n + i], *o);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn four_at_once_equal_four_single_calls() {
        let mut s = 0xbb67_ae85_84ca_a73bu64;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for n in (0..=40).chain([127, 128, 129]) {
            for _ in 0..8 {
                let mut f = || (xorshift(&mut s) >> 40) as f32 / (1u64 << 21) as f32 - 4.0;
                let a: Vec<f32> = (0..4 * n).map(|_| f()).collect();
                let w: [f32; 4] = std::array::from_fn(|_| f());
                let start: Vec<f32> = (0..n).map(|_| f()).collect();
                // Any finite bit pattern, denormals included.
                let h: Vec<u16> = (0..4 * n)
                    .map(|_| {
                        let h = xorshift(&mut s) as u16;
                        if f16::from_bits(h).is_finite() {
                            h
                        } else {
                            h & 0x83ff
                        }
                    })
                    .collect();
                let (mut b0, mut b1) = (vec![0f32; 4 * n], vec![f32::NAN; 4 * n]);
                widen_f16_scalar(&mut b0, &h);
                widen_f16(&mut b1, &h);
                assert_eq!(bits(&b0), bits(&b1), "widen {n}");

                let want: Vec<f32> = (0..4)
                    .map(|r| dot_f16_scalar(&a[r * n..(r + 1) * n], &h[..n]))
                    .collect();
                assert_eq!(bits(&want), bits(&dot4_scalar(&a, &b0[..n])), "dot4 {n}");
                assert_eq!(bits(&want), bits(&dot4(&a, &b0[..n])), "dot4 {n}");

                let mut want = start.clone();
                for r in 0..4 {
                    axpy_f16_scalar(&mut want, w[r], &h[r * n..(r + 1) * n]);
                }
                let (mut o0, mut o1) = (start.clone(), start);
                axpy4_scalar(&mut o0, w, &b0);
                axpy4(&mut o1, w, &b0);
                assert_eq!(bits(&want), bits(&o0), "axpy4 {n}");
                assert_eq!(bits(&want), bits(&o1), "axpy4 {n}");
            }
        }
    }

    #[test]
    fn dispatch_equals_scalar_bit_for_bit() {
        let mut s = 0x6a09_e667_f3bc_c908u64;
        for len in (0..=40).chain([127, 128, 129, 256, 1000]) {
            for _ in 0..8 {
                let mut f = || (xorshift(&mut s) >> 40) as f32 / (1u64 << 21) as f32 - 4.0;
                let a: Vec<f32> = (0..len).map(|_| f()).collect();
                let w = f();
                let start: Vec<f32> = (0..len).map(|_| f()).collect();
                // Any finite bit pattern, denormals included.
                let b: Vec<u16> = (0..len)
                    .map(|_| {
                        let h = xorshift(&mut s) as u16;
                        if f16::from_bits(h).is_finite() {
                            h
                        } else {
                            h & 0x83ff
                        }
                    })
                    .collect();
                assert_eq!(dot_f16(&a, &b).to_bits(), dot_f16_scalar(&a, &b).to_bits());
                let (mut o0, mut o1) = (start.clone(), start);
                axpy_f16_scalar(&mut o0, w, &b);
                axpy_f16(&mut o1, w, &b);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&o0), bits(&o1), "len {len}");
            }
        }
    }
}
