# Prefill A/B on the Pi (2026-12-24 and 25, exploratory)

`pi/prefill-ab.sh`; four logs in `data/raw/prefill-ab/`, `ab-20261224.log` for this section and the next. `harness/analysis/prefill_ab.py` summarises the valid runs only; the 1.7B rows of the first table use all six runs and were computed separately. "M9's binary" is the one of its first campaign (6e42d47), before all of these changes. Not a campaign: no frozen spec, no llama.cpp in it.

pp512, T=4, six rounds in balanced order, median tok/s and median paired ratio to base:

| Model | base (M9's binary) | rows (de69472) | attn (77bd1bf) |
|---|---|---|---|
| 1.7B Q8_0 | 69.5 | 74.8 (1.075) | 84.1 (1.209) |
| 1.7B Q4_0 | 67.3 | 71.9 (1.068) | 80.6 (1.196) |
| 0.6B Q8_0 | 135.5 | 146.4 (1.080) | 188.1 (1.390) |
| 0.6B Q4_0 | 134.3 | 144.6 (1.076) | 185.4 (1.381) |

- **Heat:** 27 of 36 1.7B runs and 3 of 36 0.6B runs peaked at 75.4-77.7 C, above METHOD.md's 75 C gate, probably because runs started at up to 60.6 C. The 1.7B rows above include them; no throttle bit was set, and runs below the gate give the same ratios within 0.6 % (one valid pair per ratio for each 1.7B model). The 0.6B rows use valid runs only. Quote none of this as a result; a campaign has to confirm it.
- **Same output:** attn was compared on one thread only (four models, identical), because that comparison ran `dump` without `--threads`; rows was not compared. dec and kv are covered below. Unit tests pass on the A76 (25 + 36).
- **Generation at depth 0:** 1.7B Q4_0, T=2: ratio 0.999 [0.983, 1.017] (four rounds).
- **Profile (attn), pp512 at T=4**, one run each; the times before are from M9's `m9-extras-prof-20261223T120216Z.log`: attention 1617 to 858 ms (1.7B Q4_0), 1627 to 853 ms (0.6B Q4_0): 1.9x. The single-thread steps went from 922 to about 420 ms and 530 to about 250 ms: 2.1-2.2x, not 4x. On 1.7B Q4_0 the matrix products are now 77 % of the time.

## Depth 2048

- **Heat:** 2048-token prompts at T=4 still reach 78-79 C on 1.7B with the new binary (watchdog at 78.5 C). That is one run per model, started near 59 C. At T=3 the one run (1.7B Q4_0, profiled) peaked at 74.35 C.
- **Generation is slow mainly because attention uses one thread.** `decode.rs` passes the pool one chunk of `q_dim` values, so `par_chunks_mut` has a single chunk to hand out whatever `threads` is. 1.7B Q4_0 at T=3 takes about 400 ms per token at depth 2048 against about 90 at depth 0; only attention depends on the depth. The profile of this run mixes the prompt with the 12 generated tokens, so the attention time per token is inferred, not read.
- **Fixed in e6d05ac**, measured below.

## Generation with split attention (dec = e6d05ac)

Log `ab2-20261224.log`: attn against dec, order alternating, runs started below 57 C, 24 tokens at depth 2048. All 41 runs valid, highest 73.8 C. Median tok/s, three rounds (T=2: two):

| Model | T | attn | dec | paired ratio [min, max] |
|---|---|---|---|---|
| 1.7B Q8_0 | 3 | 2.09 | 4.15 | 1.99 [1.98, 1.99] |
| 1.7B Q4_0 | 3 | 2.48 | 6.05 | 2.44 [2.44, 2.44] |
| 0.6B Q8_0 | 3 | 2.71 | 7.67 | 2.82 [2.82, 2.83] |
| 0.6B Q4_0 | 3 | 2.92 | 9.43 | 3.23 [3.23, 3.26] |
| 1.7B Q4_0 | 2 | 2.58 | 5.54 | 2.15 [2.14, 2.15] |

- **Depth 0** (1.7B Q4_0, 48 tokens): ratio 1.014 at T=2, 1.009 at T=3, in three rounds, so no loss seen on this model.
- **Against llama.cpp:** M9's pilot had it at 3.26 (1.7B Q8_0) and 4.24 tok/s (1.7B Q4_0) at T=3. That is one round from another session, of the faster of its two builds, over 128 tokens instead of 24, and llama.cpp was faster still at T=4 (3.51 and 4.77). The comparison is only a hint.
- **Still depth-dependent:** 1.7B Q4_0 at T=3 makes 6.05 tok/s at depth 2048 against 11.2 at depth 0. The cache was laid out by position, so a head jumped 2 KB from key to key; the next section reduces that.
- **Heat:** T=3 at depth 2048 peaked at 71.0-73.8 C when started below 57 C.

## Cache laid out per head (kv = 1ffff72)

Log `ab4-20261225.log`: dec against kv, order alternating, runs started below 57 C (one depth-0 run at 57.3 C). The cache order is `[head][position][values]` instead of `[position][head][values]`, so a head reads its keys and values as one block; the arithmetic is unchanged. All 53 speed runs valid, highest 74.35 C. Median tok/s, three rounds (T=2 at depth 2048: two):

| Test | Model | T | dec | kv | paired ratio [min, max] |
|---|---|---|---|---|---|
| tg24 at depth 2048 | 1.7B Q8_0 | 3 | 4.14 | 4.91 | 1.19 [1.18, 1.19] |
| | 1.7B Q4_0 | 3 | 6.05 | 7.81 | 1.29 [1.27, 1.29] |
| | 0.6B Q8_0 | 3 | 7.62 | 10.68 | 1.40 [1.39, 1.42] |
| | 0.6B Q4_0 | 3 | 9.26 | 14.70 | 1.58 [1.56, 1.59] |
| | 1.7B Q4_0 | 2 | 5.52 | 7.72 | 1.40 [1.39, 1.40] |
| tg48 at depth 0 | 1.7B Q4_0 | 2 | 11.68 | 11.93 | 1.02 [1.00, 1.04] |
| | 1.7B Q4_0 | 3 | 11.21 | 11.21 | 1.00 [1.00, 1.00] |
| pp512 | 1.7B Q4_0 | 4 | 80.8 | 81.0 | 1.00 [0.99, 1.00] |
| | 0.6B Q4_0 | 4 | 183.7 | 187.0 | 1.02 [0.99, 1.02] |

- **Same output:** kv on 1, 2, 3 and 4 threads against M9's first binary (the engine before all of these changes) on one thread, all four models: 16 of 16 byte-identical. Unit tests pass on the A76 (25 + 37).
- **No loss seen on short contexts** in three rounds, although one new token now writes to 16 places per layer instead of 2. Only Q4_0 was measured, and depth 0 only on 1.7B.
- **T=2 is now within about 1 % of T=3** for 1.7B Q4_0 at depth 2048 (7.72 against 7.81), about 5 C cooler.
- **Heat:** the highest kv peak per model was up to 1.1 C above dec's at depth 2048 (up to 1.65 C within a pair), 0.65 C under the 75 C gate at worst. A campaign on it needs its own pilot.

## Same output on 1 to 4 threads

Log `ab3-20261224.log`: `dump --numerics quant` of dec on 1, 2, 3 and 4 threads against M9's binary on one thread, all four models: 16 of 16 byte-identical (logits and hidden states of 300- and 37-token prompts, then 8 greedy tokens each with their top logits). Depth 2048 itself is covered by the unit test in the 1.7B shape, not by a real-model comparison.
