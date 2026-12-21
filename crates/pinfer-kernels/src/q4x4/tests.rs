use half::f16;
use proptest::prelude::*;
use proptest::test_runner::{RngAlgorithm, TestRng, TestRunner};

use super::*;
use crate::quant::{quantize_row_q8_0, vec_dot_q4_0_q8_0};

/// A runner with a fixed seed, so CI, QEMU and the Pi test the same cases.
fn runner(cases: u32) -> TestRunner {
    let config = ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    };
    TestRunner::new_with_rng(config, TestRng::deterministic_rng(RngAlgorithm::ChaCha))
}

/// One stored Q4_0 block: any finite fp16 scale (of the sizes real weights
/// have, and some extremes) and any 16 bytes.
fn block() -> impl Strategy<Value = Vec<u8>> {
    let scale = prop_oneof![
        8 => (-0.1f32..0.1).prop_map(|v| f16::from_f32(v).to_bits()),
        1 => Just(0u16),
        1 => Just(0x0001u16),
        1 => Just(f16::from_f32(300.0).to_bits()),
    ];
    (scale, prop::collection::vec(any::<u8>(), QK / 2)).prop_map(|(s, q)| {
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
            let mut xd16 = vec![0f32; nb];
            scale_act(&xd, &mut xd16);
            let mut quants = vec![0xaau8; nb * QUANT_BYTES];
            let mut scales = vec![0xaau8; nb * SCALE_BYTES];
            let refs: [Option<&[u8]>; ROWS] =
                std::array::from_fn(|r| rows.get(r).map(|v| v.as_slice()));
            pack(refs, &mut quants, &mut scales);
            // A missing row is a zero row.
            let zero = vec![0u8; nb * Q4_0_BYTES];
            let want: [f32; ROWS] =
                std::array::from_fn(|r| vec_dot_q4_0_q8_0(rows.get(r).unwrap_or(&zero), &xd, &xq));
            let scalar = gemv_scalar(&quants, &scales, &xd16, &xq);
            let active = gemv(&quants, &scales, &xd16, &xq);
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
                let mut got = vec![1u8; nb * Q4_0_BYTES];
                unpack(&quants, &scales, lane, &mut got);
                let want = rows
                    .get(lane)
                    .cloned()
                    .unwrap_or_else(|| vec![0; nb * Q4_0_BYTES]);
                prop_assert_eq!(got, want);
            }
            Ok(())
        })
        .unwrap();
}

/// Every sdot lane at its extreme (nibble 0 means -8, activations -128): no
/// saturation on the way, and the exact integer result comes out.
#[test]
fn extreme_values_do_not_saturate() {
    let nb = 3;
    let one = f16::from_f32(1.0).to_bits().to_le_bytes();
    let row: Vec<u8> = (0..nb)
        .flat_map(|_| one.into_iter().chain([0x00u8; QK / 2]))
        .collect();
    let mut quants = vec![0u8; nb * QUANT_BYTES];
    let mut scales = vec![0u8; nb * SCALE_BYTES];
    pack(
        [Some(&row); ROWS].map(|r| r.map(|v| v.as_slice())),
        &mut quants,
        &mut scales,
    );
    let xd16 = vec![1.0f32 * 0.0625; nb];
    let xq = vec![-128i8; nb * QK];
    // (0 - 8) * -128 = 1024 per element.
    let want = (nb * QK) as f32 * 1024.0;
    assert_eq!(gemv(&quants, &scales, &xd16, &xq), [want; ROWS]);
}

/// Nibble 15 means +7; check the sign handling of the xor trick on both
/// halves of a byte with distinct values.
#[test]
fn nibble_values_and_halves() {
    let one = f16::from_f32(1.0).to_bits().to_le_bytes();
    // byte i: low nibble i, high nibble 15 - i.
    let mut row = one.to_vec();
    row.extend((0..16u8).map(|i| i | ((15 - i) << 4)));
    let mut quants = vec![0u8; QUANT_BYTES];
    let mut scales = vec![0u8; SCALE_BYTES];
    pack([Some(&row), None, None, None], &mut quants, &mut scales);
    let xq: Vec<i8> = (0..32).map(|j| (j * 3 - 40) as i8).collect();
    let want: i32 = (0..32)
        .map(|j| {
            let nib = if j < 16 { j } else { 15 - (j - 16) };
            (nib - 8) * (j * 3 - 40)
        })
        .sum();
    let got = gemv_scalar(&quants, &scales, &[0.0625], &xq);
    // sumi16 = 16 * want, the scale 1.0, the activation scale 1/16: exact.
    assert_eq!(got[0], want as f32);
}
