# M7 results: prefill GEMM, tiled attention, per-phase threads

Pi 5 (4x A76, 8 GB), kernel `6.12.105-lab+`, benchmode on, temperature gate 75 °C. Campaign binaries built from commit `3c2ffd3` (`aarch64-unknown-linux-musl`, `target-cpu=cortex-a76`); window 1 used `dd42b20` (same kernels, old default blocking `2,1,64,64`). llama.cpp b13385 on the same GGUF files. Methods: `docs/METHOD.md` §8. Raw data: `data/raw/m7-{window1,prefill,decode,prefill-06b}/`.

## Done test

Window 2 ran unattended on 2026-12-22, 13:31-15:54 UTC (Pi clock): 232 counted runs, 0 invalid, 0 retried, throttle bits 0, firmware clock 2.40 GHz throughout, hottest run 73.3 °C (`m7-prefill`), 66.7 °C (`m7-decode`), 69.4 °C (`m7-prefill-06b`). Ceilings were taken at the start and end of `m7-prefill` only and agree: SDOT 153.5 GOP/s on one core and 614.1 on four both times, membw read within 1.3 %. `m7-decode` and `m7-prefill-06b` have no ceilings of their own. Logs: `data/raw/m7-window2-logs/`.

| criterion | result | verdict |
|---|---|---|
| Q8_0 pp512, 1.7B, T=4 | pinfer 70.24 tok/s vs llama.cpp (OpenMP, the faster build at T=4) 42.09: **1.669** [1.621, 1.703] (target 0.6). Best T each: pinfer T=4 70.24 vs llama.cpp (pthread) T=3 59.80: **1.175** [1.173, 1.178] | PASS |
| Q4_0 pp512, 1.7B, T=4 (also each engine's best T) | pinfer 67.66 vs llama.cpp (pthread) 94.80: **0.714** [0.701, 0.716] (target 0.6) | PASS |
| no decode regression, 1.7B tg128 against M6, same T | Q4_0 T=1-4: 1.000, 0.998, 0.985, 0.985; Q8_0: 1.000, 1.000, 0.997, 0.988 (regression = CI below 1.0 and at least 3 % down) | PASS |
| NEON GEMM == scalar on random ragged shapes (proptest) | host, QEMU cortex-a76, and on the Pi (kernels 24/24, model 35/35, each NEON and `PINFER_ISA=scalar`) | PASS |
| log-probs identical to M4/M6 | 16/16 records byte-identical (WSL x86, scalar kernels: {0.6B, 1.7B} x {Q8_0, Q4_0} x batch at default/1/4 threads, stepwise fuse all), so G1-G3 are unchanged and were not re-scored. Run at `2e76f4f` (old default blocking) and again at `75717b8` (the campaign's default `1,2,64,64`) | PASS |
| f32 golden test (WSL) | max logits NMSE 1.6e-10 (limit 1e-6) | PASS |

The Q8_0 ratio at T=4 is inflated by llama.cpp's own drop from T=3 to T=4 (below); 1.175 at each engine's best T is the fair headline. At T=1-3, where llama.cpp has no such drop, pinfer is slower on Q8_0 too.

| 1.7B pp512, tok/s | T=1 | T=2 | T=3 | T=4 |
|---|---|---|---|---|
| Q8_0 pinfer | 20.98 | 39.88 | 56.61 | 70.24 |
| Q8_0 llama.cpp (OpenMP / pthread) | 21.81 / 21.82 | 43.12 / 43.16 | 59.62 / 59.80 | 42.09 / 41.75 |
| Q4_0 pinfer | 19.98 | 38.25 | 53.74 | 67.66 |
| Q4_0 llama.cpp (OpenMP / pthread) | 27.00 / 26.98 | 52.35 / 52.20 | 74.37 / 74.21 | 94.77 / 94.80 |

In window 1 the M6 path (`--gemm-min-tokens 0`) gave 32.3 (Q8_0) and 29.2 tok/s (Q4_0) at T=4, one repetition each, so the GEMM makes prefill about 2.2-2.3x faster (exploratory).

**0.6B pp512 (N=3, reported, no gate by METHOD §8).** At T=4 against the faster llama.cpp build: Q8_0 138.52 vs 195.11 tok/s, 0.710 [0.706, 0.716]; Q4_0 134.36 vs 224.33, **0.599 [0.593, 0.605]**, on the 0.6 line and just under it. `m7_table.py` applies the 0.6 target to every model, so the 0.6B Q4_0 file says "Done test ... FAIL"; the pre-registered done test covers the 1.7B model only. The 0.6B prefill was not profiled.

**Decode.** T=3 and T=4 are 0.3-1.5 % below M6. For Q4_0 at both and Q8_0 at T=4 the CI excludes 1.0, but M6 and M7 ran in different sessions, and that CI covers run-to-run noise only, so a small code effect and a session difference cannot be told apart. It is under the 3 % rule and was not investigated.

**Other activity on the Pi.** Another project's refused start (a few ssh logins, a 3.4 MB scp) and M7's own start-up check fell at about 13:31:30-13:32:05 UTC, before the start ceilings (13:32:25) and the first run (13:33:03, an uncounted warm-up). M7's log check at about 13:34:01 fell inside round 1 of pinfer Q8_0 T=2 (39.90 tok/s; the other rounds 39.85-39.91), and its watcher logged in for a moment every 5 to 20 minutes.

## GEMM efficiency (window 1, 512 tokens, the campaign's default 1,2,64,64; SDOT peak 153.5 GOP/s per core)

| shape (rows x cols) | Q8_0 T=1 | Q8_0 T=4 | Q4_0 T=1 | Q4_0 T=4 |
|---|---|---|---|---|
| 1024 x 2048 (k, v) | 83.7 (55 %) | 323.0 (53 %) | 79.8 (52 %) | 303.4 (49 %) |
| 2048 x 2048 (q, o) | 83.4 (54 %) | 327.1 (53 %) | 78.6 (51 %) | 307.2 (50 %) |
| 6144 x 2048 (gate, up) | 83.8 (55 %) | 331.7 (54 %) | 78.5 (51 %) | 311.4 (51 %) |
| 2048 x 6144 (down) | 80.5 (52 %) | 314.1 (51 %) | 74.7 (49 %) | 296.5 (48 %) |

Tiles 2x2 and 3x2 spill (5+4 and 18+14 q-register loads+stores per block); the other four do not, and 3x2 and 1x1 are the slowest in the sweep. Exploratory data, no confidence intervals.

## Where the prefill time goes (window 1, 1.7B Q8_0 pp512, T=4, old default)

gate+up 31.0 %, attention 21.9 %, down 16.4 %, q/k/v 10.1 %, SiLU 8.7 %, o 5.1 %, panel quantisation 2.4 %, QK-norm/RoPE/KV 1.9 %. SiLU was 2.6 % at T=1, so it does not scale with threads; panel quantisation and QK-norm/RoPE also grow in share. Not changed in M7.

## Roofline: prefill is compute-bound

The bandwidth ceiling used here is 14.3 GB/s, not membw's 13.85 GB/s (T=1): llama.cpp's 0.6B decode streams 14.3 GB/s (METHOD, the M1 estimate), so membw's read kernel does not quite reach the DRAM limit, and the lower figure would overstate how close an engine is to it. With NC = 64 the weights are read about 8 times per 512-token prompt. At T=4 that is about 2.4 GB/s for Q8_0 (2.16 GB x 8 in 7.3 s) and 1.2 GB/s for Q4_0, 17 % and 8 % of the ceiling. These figures are derived from the blocking and the file sizes, not measured. Prefill is therefore limited by the kernels (about half of the SDOT peak) and by the work outside the GEMM. M6's 11.93 GB/s for Q4_0 decode at T=2 is 83 % of 14.3 GB/s (90 % of membw's T=2 figure).

## llama.cpp's 1.7B Q8_0 pp512 at T=4

Reproducible, not a measurement artefact and not an OpenMP effect: window 2 has 42.09 (OpenMP) and 41.75 (pthread) at T=4 against 59.62 and 59.80 at T=3, N=5 each; window 1 has 42.3-43.8 against 58.5-58.7, with and without `--poll 0`. The 0.6B Q8_0 and both Q4_0 models do not show it. Peak RSS is 4.06 GB for a 2.17 GB file (window 2, both builds, T=3 and T=4 alike), consistent with a second, repacked copy of the weights; the cause of the T=4 drop itself was not found. The `--no-repack` variant was not run (this llama-bench does not list the flag). The Q8_0 claim is therefore given at T=4 and at each engine's best T.

## M6's open finding: repacked weights at T >= 2 (Q8_0 1.7B)

| T | decode, --no-repack / repacked | GEMV, stored / packed layout | decode, file / anon backing |
|---|---|---|---|
| 1 | 0.873 | 0.878 | 0.998 |
| 2 | 1.071 | 1.060 | 1.029 |
| 3 | 1.067 | 1.068 | 1.007 |
| 4 | 1.128 | 1.075 | 1.027 |

Backing (anonymous or file) makes little or no difference (at most 3 % in decode, 1.3 % in the GEMV). The packed layout reproduces the decode gap at T=1-3 and about 60 % of it at T=4; the rest is unexplained (`--no-repack` also runs without the fusions). Input for M9's thread-scaling work.
