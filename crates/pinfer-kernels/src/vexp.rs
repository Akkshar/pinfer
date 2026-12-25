//! `exp` for four floats at a time, and the two steps that need it: softmax
//! and `silu(gate) * up`.
//!
//! `x = n ln 2 + r` with `n` a whole number and `|r| <= ln 2 / 2`, so
//! `exp(x) = 2^n * exp(r)`. `exp(r)` is a polynomial of degree 6 whose own
//! error is 4e-9 relative; the result is within 1.01 units in the last place of
//! the exact value (tested).
//!
//! The scalar and the NEON code do the same operations in the same order, so
//! they give the **same bits** (NaNs aside), and unlike the C library's `exp`
//! the same on every target.

/// Below this, `exp` gives 0. (Normal results would end at -87.34.)
const LOW: f32 = -87.0;
/// Above this, the exponent would overflow: `exp` gives `exp(HIGH)`.
const HIGH: f32 = 88.0;
const LOG2_E: f32 = std::f32::consts::LOG2_E;
/// `ln 2` in two parts: `n * LN2_HI` is exact for every `n` here.
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
/// Coefficients of r^2 ... r^6 (minimax for the relative error).
const C: [f32; 5] = [
    0.499_999_94,
    0.166_665_21,
    0.041_668_39,
    0.008_368_745,
    0.001_381_453_9,
];

/// `exp(x)`: 0 below -87, `exp(88)` above 88, NaN for NaN.
#[inline]
pub fn exp(x: f32) -> f32 {
    if x < LOW {
        return 0.0;
    }
    let x = if x > HIGH { HIGH } else { x };
    let n = (x * LOG2_E).round_ties_even();
    let r = n.mul_add(-LN2_HI, x);
    let r = n.mul_add(-LN2_LO, r);
    let p = C[4].mul_add(r, C[3]);
    let p = p.mul_add(r, C[2]);
    let p = p.mul_add(r, C[1]);
    let p = p.mul_add(r, C[0]);
    // exp(r) = 1 + (r + r^2 p)
    let e = (r * r).mul_add(p, r) + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// `gate[i] = silu(gate[i]) * up[i]`.
///
/// # Panics
/// If the lengths differ.
pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "silu_mul: length mismatch");
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths match.
        return unsafe { neon::silu_mul(gate, up) };
    }
    silu_mul_scalar(gate, up);
}

/// The scalar reference of [`silu_mul`].
///
/// # Panics
/// If the lengths differ.
pub fn silu_mul_scalar(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "silu_mul: length mismatch");
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

/// In-place softmax (max-subtracted). The sum is taken in f64, in four
/// interleaved parts.
pub fn softmax(s: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON.
        return unsafe { neon::softmax(s) };
    }
    softmax_scalar(s);
}

/// The scalar reference of [`softmax`].
pub fn softmax_scalar(s: &mut [f32]) {
    let m = max(s);
    let mut sums = [0f64; 4];
    for v in s.chunks_mut(4) {
        for (v, sum) in v.iter_mut().zip(&mut sums) {
            *v = exp(*v - m);
            *sum += f64::from(*v);
        }
    }
    normalise(s, sums);
}

fn max(s: &[f32]) -> f32 {
    let mut m = [f32::NEG_INFINITY; 8];
    let (whole, rest) = s.as_chunks::<8>();
    for v in whole {
        for (m, &v) in m.iter_mut().zip(v) {
            *m = if v > *m { v } else { *m };
        }
    }
    m.iter()
        .chain(rest)
        .fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m })
}

fn normalise(s: &mut [f32], sums: [f64; 4]) {
    // Hugging Face divides each term by the sum; the same rounding up to
    // 1 ulp, and one division instead of n.
    let inv = (1.0 / ((sums[0] + sums[2]) + (sums[1] + sums[3]))) as f32;
    for v in s {
        *v *= inv;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{C, HIGH, LN2_HI, LN2_LO, LOG2_E, LOW};

    /// [`super::exp`] of four values.
    #[inline]
    #[target_feature(enable = "neon")]
    pub fn exp(x: float32x4_t) -> float32x4_t {
        let low = vcltq_f32(x, vdupq_n_f32(LOW));
        // vminq keeps a NaN.
        let x = vminq_f32(x, vdupq_n_f32(HIGH));
        let n = vrndnq_f32(vmulq_n_f32(x, LOG2_E));
        let r = vfmsq_n_f32(x, n, LN2_HI);
        let r = vfmsq_n_f32(r, n, LN2_LO);
        let p = vfmaq_n_f32(vdupq_n_f32(C[3]), r, C[4]);
        let p = vfmaq_f32(vdupq_n_f32(C[2]), p, r);
        let p = vfmaq_f32(vdupq_n_f32(C[1]), p, r);
        let p = vfmaq_f32(vdupq_n_f32(C[0]), p, r);
        let e = vaddq_f32(vfmaq_f32(r, vmulq_f32(r, r), p), vdupq_n_f32(1.0));
        let two_n = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
        let y = vmulq_f32(e, vreinterpretq_f32_s32(two_n));
        vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(y), low))
    }

    /// # Safety
    /// The CPU must support NEON, and the lengths must match.
    #[target_feature(enable = "neon")]
    pub unsafe fn silu_mul(gate: &mut [f32], up: &[f32]) {
        let one = vdupq_n_f32(1.0);
        let (g4, g1) = gate.as_chunks_mut::<4>();
        let (u4, u1) = up.as_chunks::<4>();
        for (g, u) in g4.iter_mut().zip(u4) {
            // SAFETY: four floats each.
            unsafe {
                let x = vld1q_f32(g.as_ptr());
                let s = vdivq_f32(x, vaddq_f32(one, exp(vnegq_f32(x))));
                vst1q_f32(g.as_mut_ptr(), vmulq_f32(s, vld1q_f32(u.as_ptr())));
            }
        }
        super::silu_mul_scalar(g1, u1);
    }

    /// # Safety
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    pub unsafe fn softmax(s: &mut [f32]) {
        let m = super::max(s);
        let mv = vdupq_n_f32(m);
        let (mut lo, mut hi) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
        let (s4, s1) = s.as_chunks_mut::<4>();
        for v in s4 {
            // SAFETY: four floats.
            unsafe {
                let e = exp(vsubq_f32(vld1q_f32(v.as_ptr()), mv));
                vst1q_f32(v.as_mut_ptr(), e);
                lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(e)));
                hi = vaddq_f64(hi, vcvt_high_f64_f32(e));
            }
        }
        let mut sums = [0f64; 4];
        // SAFETY: two doubles each.
        unsafe {
            vst1q_f64(sums.as_mut_ptr(), lo);
            vst1q_f64(sums.as_mut_ptr().add(2), hi);
        }
        for (v, sum) in s1.iter_mut().zip(&mut sums) {
            *v = super::exp(*v - m);
            *sum += f64::from(*v);
        }
        super::normalise(s, sums);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values over the whole useful range, plus the special ones.
    fn values() -> Vec<f32> {
        let mut v: Vec<f32> = (-100_000..=100_000).map(|i| i as f32 * 1.003e-3).collect();
        v.extend([
            0.0,
            -0.0,
            1e-30,
            -1e-30,
            f32::MIN_POSITIVE,
            1e-45,
            1e30,
            -1e30,
        ]);
        v.extend([LOW, HIGH, LOW.next_down(), HIGH.next_up()]);
        v.extend([f32::INFINITY, f32::NEG_INFINITY]);
        v
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Every 61st float from -87 to 88 against the exact value.
    #[test]
    fn exp_is_accurate_to_about_one_ulp() {
        let mut worst = 0f64;
        let ranges = [(0u32, HIGH.to_bits()), (0x8000_0000, LOW.to_bits())];
        for (a, b) in ranges {
            for i in (a..=b).step_by(61) {
                let x = f32::from_bits(i);
                let want = f64::from(x).exp();
                let ulp = f64::from((want as f32).next_up()) - f64::from(want as f32);
                worst = worst.max((f64::from(exp(x)) - want).abs() / ulp);
            }
        }
        println!("worst error {worst:.3} ulp");
        assert!(worst < 1.01, "{worst} ulp");
    }

    #[test]
    fn exp_at_the_edges() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-0.0), 1.0);
        assert_eq!(exp(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp(LOW.next_down()).to_bits(), 0);
        assert!(exp(LOW) >= f32::MIN_POSITIVE);
        // The cut-offs as numbers, so that a changed constant shows.
        assert!((f64::from(exp(-87.0)) / (-87f64).exp() - 1.0).abs() < 2e-7);
        assert!((f64::from(exp(88.0)) / 88f64.exp() - 1.0).abs() < 2e-7);
        assert!(exp(f32::INFINITY).is_finite());
        assert_eq!(exp(f32::INFINITY), exp(HIGH));
        assert!(exp(f32::NAN).is_nan());
        assert_eq!(silu(200.0), 200.0);
        assert!(silu(-200.0).abs() < 1e-30);
        let mut s = [1.0, f32::NAN, 2.0, 3.0, 4.0];
        softmax(&mut s);
        assert!(s.iter().any(|v| v.is_nan()), "a NaN must not disappear");
        let mut g = [1.0, f32::NAN, 2.0, 3.0];
        silu_mul(&mut g, &[1.0; 4]);
        assert!(g[1].is_nan() && !g[0].is_nan());
    }

    /// The largest value at every place of every length: everything far below
    /// it must be exactly 0, and ordinary values must match an f64 softmax.
    #[test]
    fn softmax_finds_the_maximum_anywhere() {
        for n in 1..=35 {
            for at in 0..n {
                for f in [softmax, softmax_scalar] {
                    let mut s = vec![-50.0; n];
                    s[at] = 150.0;
                    f(&mut s);
                    assert!(
                        s.iter().enumerate().all(|(i, &v)| v == f32::from(i == at)),
                        "n={n} at={at} {s:?}"
                    );
                    let x: Vec<f32> = (0..n)
                        .map(|i| {
                            if i == at {
                                9.5
                            } else {
                                (i * 7 % 13) as f32 - 4.25
                            }
                        })
                        .collect();
                    let sum: f64 = x.iter().map(|&v| f64::from(v).exp()).sum();
                    let mut s = x.clone();
                    f(&mut s);
                    for (&x, &got) in x.iter().zip(&s) {
                        let want = f64::from(x).exp() / sum;
                        assert!((f64::from(got) / want - 1.0).abs() < 4e-7, "n={n} at={at}");
                    }
                }
            }
        }
    }

    /// The NEON `exp` itself, on floats from the whole range and around every
    /// place where the rounding of `n`, a cut-off or the sign matters.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_exp_equals_scalar_bit_for_bit() {
        use std::arch::aarch64::{vld1q_f32, vst1q_f32};
        let mut x: Vec<f32> = (0..u32::MAX - 1500)
            .step_by(1499)
            .map(f32::from_bits)
            .collect();
        let mut around = |c: f32| {
            let b = c.to_bits();
            x.extend((b.saturating_sub(8)..=b.saturating_add(8)).map(f32::from_bits));
        };
        for half in -256..=256 {
            around(half as f32 * 0.5 / LOG2_E);
        }
        [
            LOW,
            -LOW,
            HIGH,
            -HIGH,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]
        .into_iter()
        .for_each(&mut around);
        for v in x.as_chunks::<4>().0 {
            let mut got = [0f32; 4];
            // SAFETY: every aarch64 CPU this runs on has NEON; four floats each.
            unsafe { vst1q_f32(got.as_mut_ptr(), neon::exp(vld1q_f32(v.as_ptr()))) };
            for (&x, &got) in v.iter().zip(&got) {
                let want = exp(x);
                assert!(
                    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                    "exp({x:e}) = {got:e}, the scalar code gives {want:e}"
                );
            }
        }
    }

    #[test]
    fn dispatch_equals_scalar_bit_for_bit() {
        let x = values();
        let up: Vec<f32> = x.iter().rev().map(|v| v.clamp(-3.0, 3.0)).collect();
        let (mut a, mut b) = (x.clone(), x.clone());
        silu_mul(&mut a, &up);
        silu_mul_scalar(&mut b, &up);
        let same = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan())
        };
        assert!(same(&a, &b));
        // Finite values only, in pieces of every length.
        let x: Vec<f32> = x.into_iter().filter(|v| v.is_finite()).collect();
        for n in (0..40).chain([255, 512, 2049]) {
            for start in [0, 50_000, 99_000, 150_000, x.len() - 2049] {
                let (mut a, mut b) = (x[start..start + n].to_vec(), x[start..start + n].to_vec());
                softmax(&mut a);
                softmax_scalar(&mut b);
                assert_eq!(bits(&a), bits(&b), "n={n} start={start}");
                if n > 0 {
                    let sum: f64 = a.iter().map(|&v| f64::from(v)).sum();
                    assert!((sum - 1.0).abs() < 1e-5, "n={n} start={start} sum {sum}");
                }
            }
        }
    }
}
