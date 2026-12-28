# Where prompt processing loses time (2026-12-23)

Not a result to publish: an analysis of M9's per-op profile (`data/raw/m9-extras/` on `m9-campaign`), recomputed with `harness/analysis/m9_prof_check.py` rather than `report.py`. One repetition per cell, `prof` build. Projections are arithmetic on that profile, not measurements.

## Finding

pp512 at T=4, in ms:

| Model | Total | Matrix products | Attention | Steps on one thread | llama.cpp's total, best T |
|---|---|---|---|---|---|
| 1.7B Q8_0 | 7268 | 4494 | 1638 (23 %) | 925 (13 %) | 8589 |
| 1.7B Q4_0 | 7541 | 4803 | 1617 (21 %) | 922 (12 %) | 5392 |
| 0.6B Q8_0 | 3688 | 1471 | 1569 (43 %) | 528 (14 %) | 2626 |
| 0.6B Q4_0 | 3804 | 1535 | 1627 (43 %) | 530 (14 %) | 2272 |

1. **Some steps never use more than one thread.** SiLU times gate (`silu_mul`), q/k norm + RoPE + cache write, both RMSNorms and both residual adds are plain loops in `forward.rs`. Their time is the same at T=1 and T=4 (1.7B Q8_0: 927 and 925 ms). SiLU is about two thirds of it and calls a scalar `exp` per value.
2. **Attention is slow for what it does.** On one core it runs at 5.4 GOP/s; the A76's f32 FMLA limit is 38.4 GOP/s (`tools/peakops`). `attn_tile` calls `dot_f16` once per (query, key) pair, so each fp16 key is widened again for up to 32 query rows (16 rows x 2 heads), and `axpy_f16` loads and stores the output for every key.
3. **The matrix products are not the main gap on 0.6B**, where they take 1535 of 3804 ms. On 1.7B Q4_0 they take 4803 ms, 89 % of llama.cpp's whole time, so parity there would need faster products as well.

## What fixing it could give

pinfer / llama.cpp, each at its best T:

| Model | Now | Single-thread steps on 4 threads | ... and attention 2x faster | ... and attention 3x faster |
|---|---|---|---|---|
| 1.7B Q8_0 | 1.18 | 1.30 | 1.49 | 1.56 |
| 1.7B Q4_0 | 0.71 | 0.78 | 0.89 | 0.93 |
| 0.6B Q8_0 | 0.70 | 0.78 | 1.02 | 1.14 |
| 0.6B Q4_0 | 0.60 | 0.67 | 0.88 | 0.98 |

The second column assumes perfect scaling, so it is an upper bound. 2x and 3x for attention are what-ifs, not estimates.

Generation is a different problem: at T=2, attention is 3.7 of 86.9 ms per token (1.7B Q4_0). Removing all of it would only move 0.89 to 0.93; the rest is in the weight stream.

## Suggested order

1. Run the single-thread steps through the pool. Small change, and bit-identical output is expected because each value is computed independently.
2. Widen each key once per tile and compute several query rows per key, keeping the eight accumulators and their reduction order so the output stays bit-identical.
3. A vector `exp` for SiLU and softmax. This changes output bits, so it needs the M4 accuracy gates again.
4. Only then the Q4_0 GEMM.

Each step is A/B-measured on the Pi with M7's rules. None of it goes into M9: its blocks C and D must run on the same binaries as A and B.

## Checked in the generated roofline page

Recomputed totals, coverage (above 99.4 %), throttle words (all 0x0) and per-op times agree with the tables compared. Two labels mislead:

- Attention's "% peak" is against the SDOT peak, but attention is f32 work.
- Tiny steps such as the residual adds are called "memory" bound at over 100 % of DRAM bandwidth; their data is in the caches.
