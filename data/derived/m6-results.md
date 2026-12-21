# M6 results: NEON Q4_0 decode, fusions, profiler

Pi 5 (4× A76, 8 GB), kernel `6.12.105-lab+`, benchmode on, temperature gate 75 °C, ceilings at start and end of each campaign. Binaries built from commit `534d386` (`aarch64-unknown-linux-musl`, `target-cpu=cortex-a76`); the later commit `dc9150a` only changes `pi/m6-chain.sh`. llama.cpp b13385 on the same GGUF files. All campaigns: 0 invalid runs. Methods: `docs/METHOD.md` §7. Tables: `data/derived/m6-{decode,decode-06b,fusion,q8,roofline}/`.

## Done test

| criterion | result | verdict |
|---|---|---|
| Q4_0 tg128, 1.7B, best T each | pinfer T=2 11.658 tok/s vs llama.cpp (pthread) T=2 12.940: **0.901** [0.899, 0.908]; greedy 11.765: **0.909** [0.906, 0.916] (target 0.8 = 10.35 tok/s) | PASS |
| Q4_0 tg128, 0.6B, best T each | pinfer T=2 30.268 vs llama.cpp T=2 33.442: **0.905** [0.900, 0.909] | PASS (reported) |
| profiler coverage | 99.8–99.9 % of token time at T=1–4, fused and unfused | PASS (≥ 95 %) |
| every fusion has an A/B with a CI | see below | PASS |
| Q8_0 decode not below M5 (like-for-like, T=1) | 7.016 vs M5 musl 6.915 tok/s: 1.015 [1.010, 1.015], parity; T=2–4 parity | PASS |
| log-probs identical to M5 | 16/16 identical (WSL x86: 4 models/quants × batch, stepwise fuse none, fuse all, no-fast; mean KLD unchanged) | PASS (G1–G3 not re-run) |

Same-T, 1.7B Q4_0, pinfer / llama.cpp (pthread): T=1 0.969, T=2 0.905, T=3 0.884, T=4 0.865. pinfer is fastest at T=2 (11.66), llama.cpp too (12.94). pinfer streams 86 % of the membw-read ceiling at T=2 (llama.cpp 95 %), so the remaining gap is in how the cores share the bus, not in the dot-product kernel (one core: 0.97× at 76 % vs 78 % of the ceiling).

## Fusion A/B (1.7B Q4_0, tg128, `--greedy`, T=2, N=10)

| variant | tok/s | ratio vs none [95 % CI] | verdict |
|---|---|---|---|
| none | 11.123 | – | base |
| all | 11.763 | 1.058 [1.055, 1.060] | faster |
| gate_up (gate+up with SwiGLU) | 11.556 | 1.039 [1.035, 1.041] | faster |
| head (streaming top-k) | 11.281 | 1.014 [1.009, 1.017] | parity |
| norm_quant (RMSNorm + quantise) | 11.190 | 1.006 [1.003, 1.009] | parity |
| rope_kv | 11.130 | 1.001 [0.998, 1.003] | parity |
| qkv (concatenated) | 11.071 | 0.995 [0.992, 0.997] | parity |
| legacy-m5 (general pass, no fast path) | 11.243 | 1.011 [1.008, 1.012] | parity |

Only `gate_up` clears the 3 % bar alone; the four others are individually at parity and are not claimed. Together they add 1.8 % on top of `gate_up` (`all` vs `gate_up`, IQRs separate). The library default stays `--fuse none`; the headline decode numbers were measured with `--fuse all`.

## Roofline (profile build, 1.7B Q4_0, tg64, T=2, all fusions)

The matrix products are 96.9 % of the token and stream 11.93 GB/s = 90 % of the 13.25 GB/s read ceiling (head: 12.59 GB/s, 95 %). Attention is 2.1 % of the token, norms/RoPE/residuals about 1 % together. At T=1 the products reach 78 % of the ceiling, at T=3 and T=4 82 %. The compute peak is irrelevant for decode: the sdot units run at 14 % of peak at T=2 (`data/derived/m6-roofline/roofline.md`).

## Open finding: repacked vs file-mapped weights (Q8_0, T≥3)

Q8_0 1.7B, tg64: repacked anonymous memory is 12 % faster at T=1 (7.03 vs 6.21 tok/s) but 11 % slower at T=4 (5.68 vs 6.30) than `--no-repack` file-mapped weights. Not a NUMA placement problem: pages are interleaved evenly over the 8 fake nodes (policy `interleave:0-7`, 16 kB pages), `numa_miss`/`numa_foreign`/migrations are 0, the kernel has no `numa_balancing`, `numactl --interleave=all` changes nothing, TLB walks differ by 1.09×. Per 33 tokens the repacked run has 29 % more backend-stall cycles, 15 % more L2 refills and 8 % more bus accesses with 34 % fewer instructions, so the layout or its prefetch behaviour at higher T is the suspect. Staggering the worker start offsets (`--skew-pages`) moved GEMV by at most 4.5 % at T=4 and nothing at T=3. The code hooks that would separate layout from backing (`--repack-backing`, `gemv --layout/--mem`, owner first-touch repack) were not implemented; this stays open for M7. Raw: `data/raw/m6-windowB-logs/m6-numa-*.log`.
