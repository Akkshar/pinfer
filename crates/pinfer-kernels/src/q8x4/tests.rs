use half::f16;
use proptest::prelude::*;
use proptest::test_runner::{RngAlgorithm, TestRng, TestRunner};

use super::*;
use crate::quant::{quantize_row_q8_0, quantize_row_q8_0_scalar, vec_dot_q8_0_q8_0};

/// A runner with a fixed seed, so CI, QEMU and the Pi test the same cases.
fn runner(cases: u32) -> TestRunner {
    let config = ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    };
    TestRunner::new_with_rng(config, TestRng::deterministic_rng(RngAlgorithm::ChaCha))
}

/// One stored Q8_0 block: any finite fp16 scale (of the sizes real weights
/// have, and some extremes) and any 32 bytes.
fn block() -> impl Strategy<Value = Vec<u8>> {
    let scale = prop_oneof![
        8 => (-0.1f32..0.1).prop_map(|v| f16::from_f32(v).to_bits()),
        1 => Just(0u16),
        1 => Just(0x0001u16),
        1 => Just(f16::from_f32(300.0).to_bits()),
    ];
    (scale, prop::collection::vec(any::<u8>(), QK)).prop_map(|(s, q)| {
        let mut b = s.to_le_bytes().to_vec();
        b.extend(q);
        b
    })
}

fn row(nb: usize) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(block(), nb).prop_map(|b| b.concat())
}

/// Activations: ordinary values plus the awkward ones (zeros of both signs,
/// halves that test tie rounding, denormals, huge values, infinities, NaN).
fn activation() -> impl Strategy<Value = f32> {
    prop_oneof![
        16 => -8.0f32..8.0,
        2 => (-254i32..=254).prop_map(|k| k as f32 * 0.5),
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(127.0f32),
        1 => Just(f32::MIN_POSITIVE / 8.0),
        1 => Just(-1.0e30f32),
        1 => Just(f32::INFINITY),
        1 => Just(f32::NAN),
    ]
}

/// A block of activations: mostly ordinary, sometimes all zero or all tiny,
/// which exercises `d == 0` and denormal scales.
fn x_block() -> impl Strategy<Value = Vec<f32>> {
    prop_oneof![
        10 => prop::collection::vec(-8.0f32..8.0, QK),
        4 => prop::collection::vec(activation(), QK),
        1 => Just(vec![0.0f32; QK]),
        1 => prop::collection::vec((-100i32..100).prop_map(|k| k as f32 * 1.0e-42), QK),
    ]
}

fn x_row(nb: usize) -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(x_block(), nb).prop_map(|b| b.concat())
}

fn bits(v: &[f32]) -> Vec<u32> {
    // NaN payloads are not part of the contract.
    v.iter()
        .map(|x| if x.is_nan() { u32::MAX } else { x.to_bits() })
        .collect()
}

#[test]
fn quantize_dispatch_equals_scalar() {
    runner(512)
        .run(&(1usize..6).prop_flat_map(x_row), |x| {
            let nb = x.len() / QK;
            let (mut d0, mut q0) = (vec![1.0f32; nb], vec![1i8; x.len()]);
            let (mut d1, mut q1) = (vec![2.0f32; nb], vec![2i8; x.len()]);
            quantize_row_q8_0_scalar(&x, &mut d0, &mut q0);
            quantize_row_q8_0(&x, &mut d1, &mut q1);
            prop_assert_eq!(bits(&d0), bits(&d1));
            prop_assert_eq!(q0, q1);
            Ok(())
        })
        .unwrap();
}

/// The packed kernel (both paths) against the unpacked scalar reference of
/// M4, bit for bit, including ragged groups.
#[test]
fn gemv_equals_the_row_reference() {
    let strategy = (prop_oneof![1usize..10, 63usize..66], 1usize..=ROWS)
        .prop_flat_map(|(nb, n)| (prop::collection::vec(row(nb), n), x_row(nb)));
    runner(384)
        .run(&strategy, |(rows, x)| {
            let nb = x.len() / QK;
            let (mut xd, mut xq) = (vec![0f32; nb], vec![0i8; x.len()]);
            quantize_row_q8_0(&x, &mut xd, &mut xq);
            let mut quants = vec![0xaau8; nb * QUANT_BYTES];
            let mut scales = vec![0xaau8; nb * SCALE_BYTES];
            let refs: [Option<&[u8]>; ROWS] =
                std::array::from_fn(|r| rows.get(r).map(|v| v.as_slice()));
            pack(refs, &mut quants, &mut scales);
            // A missing row is a zero row (its dot product is NaN, not zero,
            // when an activation scale is infinite).
            let zero = vec![0u8; nb * Q8_0_BYTES];
            let want: [f32; ROWS] =
                std::array::from_fn(|r| vec_dot_q8_0_q8_0(rows.get(r).unwrap_or(&zero), &xd, &xq));
            let scalar = gemv_scalar(&quants, &scales, &xd, &xq);
            let active = gemv(&quants, &scales, &xd, &xq);
            prop_assert_eq!(bits(&scalar), bits(&want));
            prop_assert_eq!(bits(&active), bits(&want));
            Ok(())
        })
        .unwrap();
}

#[test]
fn unpack_inverts_pack() {
    let strategy = (1usize..5, 1usize..=ROWS)
        .prop_flat_map(|(nb, n)| (Just(nb), prop::collection::vec(row(nb), n)));
    runner(64)
        .run(&strategy, |(nb, rows)| {
            let mut quants = vec![0u8; nb * QUANT_BYTES];
            let mut scales = vec![0u8; nb * SCALE_BYTES];
            let refs: [Option<&[u8]>; ROWS] =
                std::array::from_fn(|r| rows.get(r).map(|v| v.as_slice()));
            pack(refs, &mut quants, &mut scales);
            for lane in 0..ROWS {
                let mut got = vec![1u8; nb * Q8_0_BYTES];
                unpack(&quants, &scales, lane, &mut got);
                let want = rows
                    .get(lane)
                    .cloned()
                    .unwrap_or_else(|| vec![0; nb * Q8_0_BYTES]);
                prop_assert_eq!(got, want);
            }
            Ok(())
        })
        .unwrap();
}

/// Every sdot lane at its extreme: no saturation on the way.
#[test]
fn extreme_values_do_not_saturate() {
    let nb = 3;
    let one = f16::from_f32(1.0).to_bits().to_le_bytes();
    let row: Vec<u8> = (0..nb)
        .flat_map(|_| one.into_iter().chain([0x80u8; QK]))
        .collect();
    let mut quants = vec![0u8; nb * QUANT_BYTES];
    let mut scales = vec![0u8; nb * SCALE_BYTES];
    pack(
        [Some(&row); ROWS].map(|r| r.map(|v| v.as_slice())),
        &mut quants,
        &mut scales,
    );
    let xd = vec![1.0f32; nb];
    let xq = vec![-128i8; nb * QK];
    let want = (nb * QK) as f32 * 16384.0;
    assert_eq!(gemv(&quants, &scales, &xd, &xq), [want; ROWS]);
}
