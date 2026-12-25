//! Compute kernels: scalar reference and NEON (Cortex-A76: dotprod, fp16).
//!
//! Every NEON kernel has a scalar reference and must match it: integer
//! results bit-exact, float results within 1e-6 relative (PLAN.md §5.1).
//! Dispatch goes through [`active_isa`], which `PINFER_ISA=scalar|dotprod`
//! can force (PLAN.md §3.5).

use std::fmt;
use std::sync::OnceLock;

pub mod attn;
pub mod counter;
pub mod gemm;
pub mod q4x4;
pub mod q8x4;
pub mod quant;
pub mod vexp;

/// The instruction-set path the kernels use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// Portable scalar reference code.
    Scalar,
    /// aarch64 NEON with the dotprod extension (`sdot`), as on the Cortex-A76.
    Dotprod,
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Isa::Scalar => "scalar",
            Isa::Dotprod => "dotprod",
        })
    }
}

/// The best path this CPU supports.
pub fn detected_isa() -> Isa {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Isa::Dotprod;
        }
    }
    Isa::Scalar
}

/// The path in use: [`detected_isa`], unless `PINFER_ISA` forces one.
///
/// Forcing `dotprod` on a CPU without it falls back to scalar, so a bad
/// environment variable can never cause SIGILL.
pub fn active_isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let detected = detected_isa();
        match std::env::var("PINFER_ISA").as_deref() {
            Ok("scalar") => Isa::Scalar,
            Ok("dotprod") if detected == Isa::Dotprod => Isa::Dotprod,
            _ => detected,
        }
    })
}

/// Integer dot product of two i8 slices: the scalar reference.
///
/// # Panics
/// If the slices differ in length.
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8: length mismatch");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

/// Integer dot product of two i8 slices on the [`active_isa`] path.
///
/// The sum must fit in an i32 (true for `len <= 2^17`).
///
/// # Panics
/// If the slices differ in length.
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8: length mismatch");
    match active_isa() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: active_isa() returns Dotprod only when the CPU has dotprod.
        Isa::Dotprod => unsafe { neon::dot_i8_dotprod(a, b) },
        _ => dot_i8_scalar(a, b),
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{int32x4_t, vaddq_s32, vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8};

    /// `sdot` over 64-byte steps with four independent accumulators (SDOT
    /// latency 2, throughput 2/cycle on the A76), then 16-byte steps, then a
    /// scalar tail.
    ///
    /// # Safety
    /// The CPU must support dotprod, and `a.len() == b.len()`.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_i8_dotprod(a: &[i8], b: &[i8]) -> i32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc: [int32x4_t; 4] = [vdupq_n_s32(0); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (k, acc_k) in acc.iter_mut().enumerate() {
                // SAFETY: i + 16k + 16 <= i + 64 <= n, so both 16-byte loads
                // are in bounds of a and b.
                let (va, vb) =
                    unsafe { (vld1q_s8(pa.add(i + 16 * k)), vld1q_s8(pb.add(i + 16 * k))) };
                *acc_k = vdotq_s32(*acc_k, va, vb);
            }
            i += 64;
        }
        while i + 16 <= n {
            // SAFETY: i + 16 <= n, so both loads are in bounds.
            let (va, vb) = unsafe { (vld1q_s8(pa.add(i)), vld1q_s8(pb.add(i))) };
            acc[0] = vdotq_s32(acc[0], va, vb);
            i += 16;
        }
        let sum = vaddq_s32(vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3]));
        let mut total = vaddvq_s32(sum);
        for j in i..n {
            total += i32::from(a[j]) * i32::from(b[j]);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic PRNG so the test needs no dependencies.
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn random_i8(len: usize, state: &mut u64) -> Vec<i8> {
        (0..len).map(|_| xorshift(state) as i8).collect()
    }

    #[test]
    fn dot_i8_matches_scalar_on_ragged_lengths() {
        let mut s = 0x9e37_79b9_7f4a_7c15;
        for len in (0..=300).chain([1023, 1024, 1025, 4096 + 17]) {
            let a = random_i8(len, &mut s);
            let b = random_i8(len, &mut s);
            assert_eq!(dot_i8(&a, &b), dot_i8_scalar(&a, &b), "len {len}");
        }
    }

    #[test]
    fn dot_i8_extremes() {
        let a = vec![i8::MIN; 4096];
        let b = vec![i8::MIN; 4096];
        assert_eq!(dot_i8(&a, &b), 4096 * 128 * 128);
        let c = vec![i8::MAX; 4096];
        assert_eq!(dot_i8(&a, &c), -4096 * 128 * 127);
    }

    #[test]
    fn known_value() {
        let a: Vec<i8> = (1..=20).collect();
        let b = vec![1i8; 20];
        assert_eq!(dot_i8(&a, &b), 210);
    }

    /// On aarch64 the CI runs under `qemu-aarch64 -cpu cortex-a76` and the
    /// Pi is an A76, so dotprod must be present and selected.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a76_selects_dotprod() {
        assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
        if std::env::var_os("PINFER_ISA").is_none() {
            assert_eq!(active_isa(), Isa::Dotprod);
        }
    }
}
