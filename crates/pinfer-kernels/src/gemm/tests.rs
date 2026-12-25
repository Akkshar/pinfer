use half::f16;

use super::*;
use crate::quant::{Q4_0_BYTES, Q8_0_BYTES, quantize_row_q8_0_scalar};
use crate::{q4x4, q8x4};

/// Small deterministic PRNG (xorshift64), so QEMU and the Pi test the same
/// cases as the host.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A float in about [-4, 4], sometimes zero or tiny or large.
    fn act(&mut self) -> f32 {
        match self.below(40) {
            0 => 0.0,
            1 => -0.0,
            2 => 1e-30,
            3 => 300.0,
            _ => (self.next() >> 40) as f32 / (1u64 << 21) as f32 - 4.0,
        }
    }

    /// An fp16 weight scale like real ones, with some zeros and extremes.
    fn scale(&mut self) -> [u8; 2] {
        let h = match self.below(20) {
            0 => 0u16,
            1 => 0x0001,
            2 => f16::from_f32(300.0).to_bits(),
            _ => f16::from_f32(((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2)
                .to_bits(),
        };
        h.to_le_bytes()
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// `rows` stored rows of `nb` blocks of `kind`.
fn stored_rows(rng: &mut Rng, kind: Kind, rows: usize, nb: usize) -> Vec<Vec<u8>> {
    let (bytes, quants) = match kind {
        Kind::Q8 => (Q8_0_BYTES, QK),
        Kind::Q4 => (Q4_0_BYTES, QK / 2),
    };
    (0..rows)
        .map(|_| {
            let mut row = Vec::with_capacity(nb * bytes);
            for _ in 0..nb {
                row.extend(rng.scale());
                row.extend(rng.bytes(quants));
            }
            row
        })
        .collect()
}

/// The rows packed into groups: (quants, scales) per group.
fn pack_groups(kind: Kind, rows: &[Vec<u8>], nb: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    rows.chunks(ROWS)
        .map(|ch| {
            let group: [Option<&[u8]>; ROWS] = std::array::from_fn(|i| ch.get(i).map(|r| &r[..]));
            let (qb, sb) = match kind {
                Kind::Q8 => (q8x4::QUANT_BYTES, q8x4::SCALE_BYTES),
                Kind::Q4 => (q4x4::QUANT_BYTES, q4x4::SCALE_BYTES),
            };
            let (mut q, mut s) = (vec![0u8; nb * qb], vec![0u8; nb * sb]);
            match kind {
                Kind::Q8 => q8x4::pack(group, &mut q, &mut s),
                Kind::Q4 => q4x4::pack(group, &mut q, &mut s),
            }
            (q, s)
        })
        .collect()
}

/// The reference: the GEMV of M5/M6 (scalar) per group and token.
fn reference(
    kind: Kind,
    groups: &[(Vec<u8>, Vec<u8>)],
    rows: usize,
    x: &[f32],
    cols: usize,
) -> Vec<f32> {
    let tokens = x.len() / cols;
    let nb = cols / QK;
    let mut out = vec![0f32; tokens * rows];
    for t in 0..tokens {
        let (mut d, mut q) = (vec![0f32; nb], vec![0i8; cols]);
        quantize_row_q8_0_scalar(&x[t * cols..(t + 1) * cols], &mut d, &mut q);
        let mut d16 = vec![0f32; nb];
        q4x4::scale_act(&d, &mut d16);
        for (g, (gq, gs)) in groups.iter().enumerate() {
            let v = match kind {
                Kind::Q8 => q8x4::gemv_scalar(gq, gs, &d, &q),
                Kind::Q4 => q4x4::gemv_scalar(gq, gs, &d16, &q),
            };
            for r in 0..ROWS {
                if g * ROWS + r < rows {
                    out[t * rows + g * ROWS + r] = v[r];
                }
            }
        }
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const BLOCKINGS: [Blocking; 8] = [
    Blocking::DEFAULT,
    Blocking {
        gm: 1,
        pn: 2,
        nc: 64,
        kc: 64,
    },
    Blocking {
        gm: 1,
        pn: 1,
        nc: 4,
        kc: 1,
    },
    Blocking {
        gm: 3,
        pn: 1,
        nc: 8,
        kc: 2,
    },
    Blocking {
        gm: 1,
        pn: 2,
        nc: 12,
        kc: 3,
    },
    Blocking {
        gm: 2,
        pn: 2,
        nc: 5,
        kc: 64,
    },
    Blocking {
        gm: 3,
        pn: 2,
        nc: 1000,
        kc: 1000,
    },
    Blocking {
        gm: 2,
        pn: 1,
        nc: 16,
        kc: 5,
    },
];

#[test]
fn gemm_equals_the_gemv_bit_for_bit() {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for kind in [Kind::Q8, Kind::Q4] {
        for case in 0..24 {
            let rows = 1 + rng.below(14);
            let nb = 1 + rng.below(6);
            let tokens = 1 + rng.below(11);
            let cols = nb * QK;
            let stored = stored_rows(&mut rng, kind, rows, nb);
            let groups = pack_groups(kind, &stored, nb);
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.act()).collect();
            let want = reference(kind, &groups, rows, &x, cols);
            let mut panels = Panels::new(tokens, cols);
            panels.quantize(&x);
            let get = |i: usize| (&groups[i].0[..], &groups[i].1[..]);
            let w = Weights {
                kind,
                rows,
                blocks: nb,
                group: &get,
            };
            for blk in &BLOCKINGS {
                let mut out = vec![f32::NAN; tokens * rows];
                gemm(&w, &panels, &mut out, blk);
                assert_eq!(
                    bits(&out),
                    bits(&want),
                    "{kind:?} case {case} {rows}x{cols} t={tokens} {blk:?}"
                );
            }
        }
    }
}

#[test]
fn parts_cover_the_product_exactly() {
    let mut rng = Rng(0x1319_8a2e_0370_7344);
    for kind in [Kind::Q8, Kind::Q4] {
        let (rows, nb, tokens) = (37, 4, 23);
        let cols = nb * QK;
        let stored = stored_rows(&mut rng, kind, rows, nb);
        let groups = pack_groups(kind, &stored, nb);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.act()).collect();
        let want = reference(kind, &groups, rows, &x, cols);
        let mut panels = Panels::new(tokens, cols);
        panels.quantize(&x);
        let get = |i: usize| (&groups[i].0[..], &groups[i].1[..]);
        let w = Weights {
            kind,
            rows,
            blocks: nb,
            group: &get,
        };
        // A 3 x 2 grid of parts, as threads would split it, run one by one:
        // in one pass over the blocks, and continued after every `kc`.
        let mut blockings = vec![Blocking::DEFAULT];
        for (gm, pn, kc) in [(1, 2, 1), (3, 2, 3), (2, 1, 2)] {
            blockings.push(Blocking { gm, pn, nc: 8, kc });
        }
        let grids = [(3, 2), (1, 4), (5, 1)];
        for (blk, (tm, tn)) in blockings.iter().flat_map(|b| grids.map(|g| (b, g))) {
            let mut out = vec![f32::NAN; tokens * rows];
            let om = OutMat::new(&mut out, tokens, rows, rows);
            let mut scratch = Vec::new();
            for i in 0..tm * tn {
                let gr = split_range(w.groups(), tm, i % tm);
                let pr = split_range(panels.panels(), tn, i / tm);
                // SAFETY: the parts are disjoint and run one after another.
                unsafe { gemm_part(&w, &panels, om, gr, pr, blk, &mut scratch) };
            }
            assert_eq!(bits(&out), bits(&want), "{kind:?} {tm}x{tn} {blk:?}");
        }
    }
}

fn check_tile<const GM: usize, const PN: usize>(rng: &mut Rng, kind: Kind, nb: usize) {
    let w: Vec<Vec<i8>> = (0..GM)
        .map(|_| match kind {
            Kind::Q8 => rng
                .bytes(nb * PANEL_BYTES)
                .into_iter()
                .map(|b| b as i8)
                .collect(),
            Kind::Q4 => {
                let q = rng.bytes(nb * Q4_GROUP_BYTES);
                let mut u = vec![0i8; nb * PANEL_BYTES];
                unpack_q4(&q, &mut u);
                u
            }
        })
        .collect();
    let ws: Vec<Vec<u8>> = (0..GM)
        .map(|_| (0..nb * ROWS).flat_map(|_| rng.scale()).collect())
        .collect();
    let px: Vec<Panels> = (0..PN)
        .map(|_| {
            let mut p = Panels::new(PANEL, nb * QK);
            let x: Vec<f32> = (0..PANEL * nb * QK).map(|_| rng.act()).collect();
            p.quantize(&x);
            p
        })
        .collect();
    let mut a0: Acc<GM, PN> = [[[[0.0; ROWS]; PANEL]; PN]; GM];
    for v in a0.iter_mut().flatten().flatten().flatten() {
        *v = rng.act();
    }
    let mut a1 = a0;
    let wv: [&[i8]; GM] = std::array::from_fn(|i| &w[i][..]);
    let wsv: [&[u8]; GM] = std::array::from_fn(|i| &ws[i][..]);
    let xv: [&[i8]; PN] = std::array::from_fn(|i| px[i].panel(0).0);
    let xsv: [&[f32]; PN] = std::array::from_fn(|i| px[i].panel(0).1);
    tile_scalar(kind, wv, wsv, xv, xsv, &mut a0);
    tile(kind, wv, wsv, xv, xsv, &mut a1);
    let b0: Vec<u32> = a0
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .map(|v| v.to_bits())
        .collect();
    let b1: Vec<u32> = a1
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(b0, b1, "{kind:?} {GM}x{PN} nb={nb}");
}

#[test]
fn tile_dispatch_equals_scalar_bit_for_bit() {
    let mut rng = Rng(0xa409_3822_299f_31d0);
    for kind in [Kind::Q8, Kind::Q4] {
        for nb in [1, 2, 3, 7, 64] {
            check_tile::<1, 1>(&mut rng, kind, nb);
            check_tile::<2, 1>(&mut rng, kind, nb);
            check_tile::<3, 1>(&mut rng, kind, nb);
            check_tile::<1, 2>(&mut rng, kind, nb);
            check_tile::<2, 2>(&mut rng, kind, nb);
            check_tile::<3, 2>(&mut rng, kind, nb);
        }
    }
}

#[test]
fn unpack_q4_matches_the_scalar_unpack() {
    let mut rng = Rng(0x082e_fa98_ec4e_6c89);
    for nb in [1, 2, 5] {
        let q = rng.bytes(nb * Q4_GROUP_BYTES);
        let mut out = vec![0i8; nb * PANEL_BYTES];
        unpack_q4(&q, &mut out);
        for b in 0..nb {
            for i in 0..Q4_GROUP_BYTES {
                let v = q[b * Q4_GROUP_BYTES + i];
                assert_eq!(out[b * PANEL_BYTES + i], (v << 4) as i8);
                assert_eq!(out[b * PANEL_BYTES + 64 + i], (v & 0xf0) as i8);
            }
        }
    }
}

#[test]
fn panels_hold_the_q8_0_rows() {
    let mut rng = Rng(0x4528_21e6_38d0_1377);
    let (tokens, nb) = (7, 3);
    let cols = nb * QK;
    let x: Vec<f32> = (0..tokens * cols).map(|_| rng.act()).collect();
    let mut p = Panels::new(tokens, cols);
    p.quantize(&x);
    for t in 0..8 {
        let (q, s) = p.panel(t / PANEL);
        let c = t % PANEL;
        let (mut d, mut qr) = (vec![0f32; nb], vec![0i8; cols]);
        if t < tokens {
            quantize_row_q8_0_scalar(&x[t * cols..(t + 1) * cols], &mut d, &mut qr);
        }
        for b in 0..nb {
            assert_eq!(s[b * PANEL_SCALES + c].to_bits(), d[b].to_bits());
            assert_eq!(
                s[b * PANEL_SCALES + PANEL + c].to_bits(),
                (d[b] * 0.0625).to_bits()
            );
            for j in 0..QK / 4 {
                for e in 0..4 {
                    assert_eq!(
                        q[b * PANEL_BYTES + j * 16 + 4 * c + e],
                        qr[b * QK + 4 * j + e]
                    );
                }
            }
        }
    }
}

/// Proptest (fixed seed, so the host, QEMU and the Pi run the same cases):
/// on random ragged shapes, contents and blockings, the dispatched GEMM
/// (NEON on aarch64, the scalar tile under `PINFER_ISA=scalar`) equals the
/// scalar GEMV-order reference bit for bit.
#[test]
fn proptest_gemm_equals_the_scalar_reference_on_ragged_shapes() {
    use proptest::prelude::*;
    use proptest::test_runner::{RngAlgorithm, TestRng, TestRunner};
    let config = ProptestConfig {
        cases: 96,
        failure_persistence: None,
        ..ProptestConfig::default()
    };
    let mut runner =
        TestRunner::new_with_rng(config, TestRng::deterministic_rng(RngAlgorithm::ChaCha));
    let case = (
        prop_oneof![Just(Kind::Q8), Just(Kind::Q4)],
        1usize..=21,
        1usize..=9,
        1usize..=14,
        any::<u64>(),
        (1usize..=3, 1usize..=2, 1usize..=20, 1usize..=10),
    );
    runner
        .run(&case, |(kind, rows, nb, tokens, seed, (gm, pn, nc, kc))| {
            let mut rng = Rng(seed | 1);
            let cols = nb * QK;
            let stored = stored_rows(&mut rng, kind, rows, nb);
            let groups = pack_groups(kind, &stored, nb);
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.act()).collect();
            let want = reference(kind, &groups, rows, &x, cols);
            let mut panels = Panels::new(tokens, cols);
            panels.quantize(&x);
            let get = |i: usize| (&groups[i].0[..], &groups[i].1[..]);
            let w = Weights {
                kind,
                rows,
                blocks: nb,
                group: &get,
            };
            let blk = Blocking { gm, pn, nc, kc };
            let mut out = vec![f32::NAN; tokens * rows];
            gemm(&w, &panels, &mut out, &blk);
            prop_assert_eq!(
                bits(&out),
                bits(&want),
                "{:?} {}x{} t={} {:?}",
                kind,
                rows,
                cols,
                tokens,
                blk
            );
            Ok(())
        })
        .unwrap();
}

/// Rows further apart than the product is wide, for every blocking: the sums
/// land in their own columns and the ones between stay untouched.
#[test]
fn wide_output_keeps_the_columns_past_the_rows() {
    let mut rng = Rng(0x082e_fa98_ec4e_6c89);
    for kind in [Kind::Q8, Kind::Q4] {
        for (rows, tokens, ld) in [(8, 8, 11), (12, 16, 40), (13, 9, 13), (10, 5, 17)] {
            let nb = 3;
            let stored = stored_rows(&mut rng, kind, rows, nb);
            let groups = pack_groups(kind, &stored, nb);
            let x: Vec<f32> = (0..tokens * nb * QK).map(|_| rng.act()).collect();
            let want = reference(kind, &groups, rows, &x, nb * QK);
            let mut panels = Panels::new(tokens, nb * QK);
            panels.quantize(&x);
            let get = |i: usize| (&groups[i].0[..], &groups[i].1[..]);
            let w = Weights {
                kind,
                rows,
                blocks: nb,
                group: &get,
            };
            for blk in &BLOCKINGS {
                // One more token's worth of memory after the output.
                let mut mem = vec![f32::NAN; (tokens + 1) * ld];
                let om = OutMat::new(&mut mem, tokens, ld, rows);
                let (all, pan) = ((0, w.groups()), (0, panels.panels()));
                // SAFETY: this call is the only user of `mem`.
                unsafe { gemm_part(&w, &panels, om, all, pan, blk, &mut Vec::new()) };
                for (t, row) in mem.chunks(ld).enumerate() {
                    let n = if t < tokens { rows } else { 0 };
                    let want = &want[(t * rows).min(want.len())..][..n];
                    assert_eq!(bits(&row[..n]), bits(want), "{kind:?} t={t} {blk:?}");
                    assert!(
                        row[n..].iter().all(|v| v.is_nan()),
                        "{kind:?} t={t} {blk:?}"
                    );
                }
            }
        }
    }
}

/// Every sum a block can have, converted as the NEON tile does it.
#[test]
fn float_bias_converts_every_block_sum_exactly() {
    const MAX: i32 = QK as i32 * 128 * 128;
    for s in -MAX..=MAX {
        let f = f32::from_bits((FLOAT_BIAS + s) as u32) - f32::from_bits(FLOAT_BIAS as u32);
        assert_eq!(f.to_bits(), (s as f32).to_bits(), "{s}");
    }
}

/// The largest sums there are: weights at both ends of their range against
/// activations of +-127, for whole blocks and with alternating signs.
#[test]
fn tile_equals_scalar_at_the_largest_sums() {
    let mut seen = 0i32;
    for kind in [Kind::Q8, Kind::Q4] {
        for (even, odd) in [(-128, -128), (-128, 127), (127, -128), (127, 127), (0, 0)] {
            // Q4_0 weights are multiples of 16, so 112 is their upper end.
            let w: Vec<i8> = (0..3 * PANEL_BYTES)
                .map(|i| if i % 2 == 0 { even } else { odd })
                .map(|v: i32| match kind {
                    Kind::Q8 => v as i8,
                    Kind::Q4 => (v & !15) as i8,
                })
                .collect();
            let ws: Vec<u8> = (0..3 * ROWS)
                .flat_map(|_| f16::from_f32(1.0).to_bits().to_le_bytes())
                .collect();
            for signs in [[1.0f32, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]] {
                let x: Vec<f32> = (0..PANEL * 3 * QK).map(|i| 4.0 * signs[i % 2]).collect();
                let mut p = Panels::new(PANEL, 3 * QK);
                p.quantize(&x);
                let (xq, xs) = p.panel(0);
                assert!(xq.iter().all(|q| q.unsigned_abs() == 127));
                let block: i32 = (0..QK)
                    .map(|i| {
                        let v = if i % 2 == 0 { w[0] } else { w[1] };
                        i32::from(v) * 127 * signs[i % 2] as i32
                    })
                    .sum();
                seen = seen.max(block.abs());
                let mut a0: Acc<1, 1> = [[[[0.0; ROWS]; PANEL]; 1]; 1];
                let mut a1 = a0;
                tile_scalar(kind, [&w], [&ws], [xq], [xs], &mut a0);
                tile(kind, [&w], [&ws], [xq], [xs], &mut a1);
                assert_eq!(
                    bits(a0.as_flattened().as_flattened().as_flattened()),
                    bits(a1.as_flattened().as_flattened().as_flattened()),
                    "{kind:?} {even}/{odd} {signs:?}"
                );
            }
        }
    }
    assert_eq!(seen, QK as i32 * 128 * 127);
}

/// The whole product at the largest sums, activations of -128 included: full
/// tiles, which write straight into the output, and partial ones, with the
/// blocks in one pass and continued.
#[test]
fn gemm_equals_the_gemv_at_the_largest_sums() {
    let (nb, tokens) = (3, 11);
    let one = f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut largest = 0f32;
    for kind in [Kind::Q8, Kind::Q4] {
        // The ends of the weights' range as stored: i8, or two nibbles + 8.
        let (low, high, quants) = match kind {
            Kind::Q8 => (0x80, 0x7f, QK),
            Kind::Q4 => (0x00, 0xff, QK / 2),
        };
        for rows in [12, 13] {
            // Row by row all low, all high, or alternating.
            let stored: Vec<Vec<u8>> = (0..rows)
                .map(|r| {
                    let (a, b) = [(low, low), (high, high), (low, high)][r % 3];
                    let block = (0..quants).map(|i| if i % 2 == 0 { a } else { b });
                    let block: Vec<u8> = one.into_iter().chain(block).collect();
                    block.repeat(nb)
                })
                .collect();
            let groups = pack_groups(kind, &stored, nb);
            // Token by token -128, 127, or alternating, with a scale of 1.
            let quant =
                |t: usize, i: usize| [[-128i8, -128], [127, 127], [-128, 127]][t % 3][i % 2];
            let mut panels = Panels::new(tokens, nb * QK);
            let (pq, ps) = panels.parts_mut();
            for (p, q) in pq.chunks_mut(nb * PANEL_BYTES).enumerate() {
                for (i, q) in q.iter_mut().enumerate() {
                    let t = p * PANEL + i % 16 / 4;
                    // Element 4j + e of its block; only its parity matters.
                    *q = if t < tokens { quant(t, i % 4) } else { 0 };
                }
            }
            for s in ps.chunks_mut(PANEL_SCALES) {
                s[..PANEL].fill(1.0);
                s[PANEL..].fill(0.0625);
            }
            let mut want = vec![0f32; tokens * rows];
            for t in 0..tokens {
                let q: Vec<i8> = (0..nb * QK).map(|i| quant(t, i)).collect();
                for (g, (gq, gs)) in groups.iter().enumerate() {
                    let v = match kind {
                        Kind::Q8 => q8x4::gemv_scalar(gq, gs, &vec![1.0; nb], &q),
                        Kind::Q4 => q4x4::gemv_scalar(gq, gs, &vec![0.0625; nb], &q),
                    };
                    let n = ROWS.min(rows - g * ROWS);
                    want[t * rows + g * ROWS..][..n].copy_from_slice(&v[..n]);
                }
            }
            largest = want.iter().fold(largest, |m, v| m.max(v.abs()));
            let get = |i: usize| (&groups[i].0[..], &groups[i].1[..]);
            let w = Weights {
                kind,
                rows,
                blocks: nb,
                group: &get,
            };
            for blk in &BLOCKINGS {
                let mut out = vec![f32::NAN; tokens * rows];
                gemm(&w, &panels, &mut out, blk);
                assert_eq!(bits(&out), bits(&want), "{kind:?} {rows} rows {blk:?}");
            }
        }
    }
    // Three blocks, each with the largest sum there is.
    assert_eq!(largest, (3 * QK * 128 * 128) as f32);
}

/// Activations so small that the inverse of a block's scale overflows: the
/// quants reach -128, and the dispatched kernels still equal the scalar ones.
#[test]
fn tiny_activations_equal_the_scalar_reference() {
    let mut rng = Rng(0xbe54_66cf_34e9_0c6c);
    let (rows, nb, tokens) = (9, 3, 6);
    let cols = nb * QK;
    let mut lowest = 0;
    for kind in [Kind::Q8, Kind::Q4] {
        let stored = stored_rows(&mut rng, kind, rows, nb);
        let groups = pack_groups(kind, &stored, nb);
        for size in [1e-45f32, 1e-42, 1e-38, 1e-36, 1e-5] {
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.act() * size).collect();
            let (mut d0, mut d1) = (vec![0f32; tokens * nb], vec![0f32; tokens * nb]);
            let (mut q0, mut q1) = (vec![0i8; x.len()], vec![0i8; x.len()]);
            quantize_row_q8_0_scalar(&x, &mut d0, &mut q0);
            crate::quant::quantize_row_q8_0(&x, &mut d1, &mut q1);
            assert_eq!((bits(&d0), &q0), (bits(&d1), &q1), "size {size:e}");
            lowest = lowest.min(*q0.iter().min().unwrap());
            let want = reference(kind, &groups, rows, &x, cols);
            let mut panels = Panels::new(tokens, cols);
            panels.quantize(&x);
            let get = |i: usize| (&groups[i].0[..], &groups[i].1[..]);
            let w = Weights {
                kind,
                rows,
                blocks: nb,
                group: &get,
            };
            for blk in &BLOCKINGS {
                let mut out = vec![f32::NAN; tokens * rows];
                gemm(&w, &panels, &mut out, blk);
                assert_eq!(bits(&out), bits(&want), "{kind:?} size {size:e} {blk:?}");
            }
        }
    }
    assert_eq!(lowest, -128);
}
