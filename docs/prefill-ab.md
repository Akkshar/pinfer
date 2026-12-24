# Prefill A/B on the Pi (2026-12-24, exploratory)

`pi/prefill-ab.sh`, log `data/raw/prefill-ab/ab-20261224.log`, summary `harness/analysis/prefill_ab.py`. Not a campaign: no frozen spec, no llama.cpp in it.

pp512, T=4, six rounds in balanced order, median tok/s and median paired ratio to base:

| Model | base (M9's binary) | rows (de69472) | attn (77bd1bf) |
|---|---|---|---|
| 1.7B Q8_0 | 69.5 | 74.8 (1.075) | 84.1 (1.209) |
| 1.7B Q4_0 | 67.4 | 71.9 (1.068) | 80.6 (1.196) |
| 0.6B Q8_0 | 135.5 | 146.4 (1.080) | 188.2 (1.390) |
| 0.6B Q4_0 | 134.3 | 144.6 (1.076) | 185.4 (1.381) |

- **Heat:** 27 of 36 1.7B runs and 3 of 36 0.6B runs peaked at 75.4-77.7 C, above METHOD.md's 75 C gate, because runs started at up to 60 C. The 1.7B rows above include them; no throttle bit was set, and runs below the gate give the same ratios within 0.6 % (1.7B Q8_0: one valid run per binary). The 0.6B rows use valid runs only. Quote none of this as a result; a campaign has to confirm it.
- **Same output:** `dump --numerics quant` files of base and attn are byte-identical for all four models (300 and 37 prompt tokens, 8 greedy). Unit tests pass on the A76 (25 + 36).
- **Generation at depth 0:** 1.7B Q4_0, T=2: ratio 0.999 (four rounds).
- **Profile (attn), pp512 at T=4:** attention 1617 to 858 ms (1.7B Q4_0), 1627 to 853 ms (0.6B Q4_0): 1.9x. The single-thread steps went from 922 to about 420 ms and 530 to about 250 ms: 2.1-2.2x, not 4x. On 1.7B Q4_0 the matrix products are now 77 % of the time.

## Depth 2048

- **Heat:** 2048-token prompts at T=4 still reach 78-79 C on 1.7B with the new binary (watchdog at 78.5 C). The faster engine does not solve the heat problem of blocks C and D. At T=3 the run peaked at 74.35 C.
- **Generation is slow because attention uses one thread.** `decode.rs` passes the pool one chunk of `q_dim` values, so `par_chunks_mut` has a single chunk to hand out whatever `threads` is. 1.7B Q4_0 at T=3 takes about 400 ms per token at depth 2048 against about 90 at depth 0; only attention depends on the depth. The profile of this run mixes the prompt with the 12 generated tokens, so the attention time per token is inferred, not read.
- **Fix to try:** split by KV head, and use the packed kernels of the prefill.
