//! Dequantisation of the tensor types the engine reads: F32, F16, BF16,
//! Q8_0 and Q4_0. Results are bit-identical to `gguf-py`'s `dequantize`
//! (checked by `harness/dequant_check.py` on every tensor of the models).

use half::f16;

use crate::error::{Error, Result};
use crate::types::GgmlType;

/// Elements per Q8_0 / Q4_0 block.
pub const QK: usize = 32;
/// Bytes per Q8_0 block: fp16 scale + 32 × i8.
pub const Q8_0_BLOCK_BYTES: usize = 34;
/// Bytes per Q4_0 block: fp16 scale + 16 bytes of packed nibbles.
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Dequantise `src` (raw tensor bytes of type `ty`) into `dst`.
///
/// `dst.len()` is the element count; it must be a multiple of the block
/// size and `src` must hold exactly that many elements.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let expected = ty.row_bytes(dst.len() as u64).ok_or(Error::BadBufferSize {
        expected: 0,
        got: dst.len() as u64,
    })?;
    if src.len() as u64 != expected {
        return Err(Error::BadBufferSize {
            expected,
            got: src.len() as u64,
        });
    }
    match ty {
        GgmlType::F32 => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*s);
            }
        }
        GgmlType::F16 => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = f16::from_bits(u16::from_le_bytes(*s)).to_f32();
            }
        }
        GgmlType::Bf16 => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = bf16_to_f32(u16::from_le_bytes(*s));
            }
        }
        GgmlType::Q8_0 => {
            let blocks = src.as_chunks::<Q8_0_BLOCK_BYTES>().0;
            for (out, blk) in dst.as_chunks_mut::<QK>().0.iter_mut().zip(blocks) {
                dequantize_block_q8_0(blk, out);
            }
        }
        GgmlType::Q4_0 => {
            let blocks = src.as_chunks::<Q4_0_BLOCK_BYTES>().0;
            for (out, blk) in dst.as_chunks_mut::<QK>().0.iter_mut().zip(blocks) {
                dequantize_block_q4_0(blk, out);
            }
        }
        other => return Err(Error::UnsupportedDequant(other.name())),
    }
    Ok(())
}

/// bf16 is the top half of an f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// One Q8_0 block: `y[i] = d * q[i]`, with `d` the fp16 scale widened to f32.
///
#[inline]
pub fn dequantize_block_q8_0(blk: &[u8; Q8_0_BLOCK_BYTES], out: &mut [f32; QK]) {
    let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
    for (o, &q) in out.iter_mut().zip(&blk[2..]) {
        *o = d * (q as i8) as f32;
    }
}

/// One Q4_0 block: `y[j] = d * ((qs[j] & 15) - 8)` for `j < 16` and
/// `y[j + 16] = d * ((qs[j] >> 4) - 8)`.
///
#[inline]
pub fn dequantize_block_q4_0(blk: &[u8; Q4_0_BLOCK_BYTES], out: &mut [f32; QK]) {
    let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
    let (lo, hi) = out.split_at_mut(QK / 2);
    for ((l, h), &b) in lo.iter_mut().zip(hi.iter_mut()).zip(&blk[2..]) {
        *l = d * ((b & 0x0f) as i32 - 8) as f32;
        *h = d * ((b >> 4) as i32 - 8) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_block() {
        let mut blk = vec![0u8; Q8_0_BLOCK_BYTES];
        blk[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        for i in 0..32 {
            blk[2 + i] = (i as i8 - 16) as u8;
        }
        let mut out = [0f32; 32];
        dequantize(GgmlType::Q8_0, &blk, &mut out).unwrap();
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, 0.5 * (i as f32 - 16.0));
        }
    }

    #[test]
    fn q4_0_block() {
        let mut blk = vec![0u8; Q4_0_BLOCK_BYTES];
        blk[..2].copy_from_slice(&f16::from_f32(2.0).to_bits().to_le_bytes());
        for j in 0..16 {
            // low nibble j, high nibble 15 - j
            blk[2 + j] = (j as u8) | ((15 - j as u8) << 4);
        }
        let mut out = [0f32; 32];
        dequantize(GgmlType::Q4_0, &blk, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], 2.0 * (j as f32 - 8.0), "low nibble {j}");
            assert_eq!(
                out[j + 16],
                2.0 * ((15 - j) as f32 - 8.0),
                "high nibble {j}"
            );
        }
    }

    #[test]
    fn negative_zero_and_specials() {
        // d < 0 times a zero quant is -0.0 (bit-exactness with numpy).
        let mut blk = vec![0u8; Q8_0_BLOCK_BYTES];
        blk[..2].copy_from_slice(&f16::from_f32(-1.0).to_bits().to_le_bytes());
        let mut out = [1f32; 32];
        dequantize(GgmlType::Q8_0, &blk, &mut out).unwrap();
        assert!(out.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
        // inf scale stays inf, 0 * inf is NaN.
        blk[..2].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
        blk[2] = 1;
        dequantize(GgmlType::Q8_0, &blk, &mut out).unwrap();
        assert_eq!(out[0], f32::INFINITY);
        assert!(out[1].is_nan());
    }

    #[test]
    fn plain_types() {
        let src: Vec<u8> = [1.5f32, -2.0, f32::INFINITY]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = [0f32; 3];
        dequantize(GgmlType::F32, &src, &mut out).unwrap();
        assert_eq!(out, [1.5, -2.0, f32::INFINITY]);

        let src: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        let mut out = [0f32; 2];
        dequantize(GgmlType::F16, &src, &mut out).unwrap();
        assert_eq!(out, [1.5, -2.0]);

        // bf16 1.5 = 0x3fc0, -2.0 = 0xc000
        let src = [0xc0, 0x3f, 0x00, 0xc0];
        dequantize(GgmlType::Bf16, &src, &mut out).unwrap();
        assert_eq!(out, [1.5, -2.0]);
    }

    #[test]
    fn f16_matches_ieee_for_every_bit_pattern() {
        // Cross-check the widening against a from-scratch IEEE conversion.
        for bits in 0..=u16::MAX {
            let got = f16::from_bits(bits).to_f32().to_bits();
            let sign = ((bits >> 15) as u32) << 31;
            let exp = ((bits >> 10) & 0x1f) as u32;
            let man = (bits & 0x3ff) as u32;
            let want = if exp == 0x1f {
                // inf / NaN: payload moves up, NaN gets quieted by hardware
                // conversions, so compare class and sign only.
                if man == 0 {
                    sign | 0x7f80_0000
                } else {
                    assert!(f32::from_bits(got).is_nan());
                    assert_eq!(got >> 31, sign >> 31);
                    continue;
                }
            } else if exp == 0 {
                // zero or subnormal: man * 2^-24 exactly
                let v = man as f32 * (1.0 / 16_777_216.0);
                sign | v.to_bits()
            } else {
                sign | ((exp + 112) << 23) | (man << 13)
            };
            assert_eq!(got, want, "f16 bits {bits:#06x}");
        }
    }

    #[test]
    fn size_checks() {
        let mut out = [0f32; 32];
        let r = dequantize(GgmlType::Q8_0, &[0; 33], &mut out);
        assert!(matches!(
            r,
            Err(Error::BadBufferSize {
                expected: 34,
                got: 33
            })
        ));
        let r = dequantize(GgmlType::Q8_0, &[0; 34], &mut out[..31]);
        assert!(matches!(r, Err(Error::BadBufferSize { .. })));
        let r = dequantize(GgmlType::Q4K, &[0; 144], &mut [0f32; 256]);
        assert!(matches!(r, Err(Error::UnsupportedDequant("Q4_K"))));
    }
}
