# Write-up #1: outline (M10, draft of 2026-12-23)

Working title (PLAN.md §8.3): *A prefill and decode roofline for LLM inference on the Raspberry Pi 5, and what a from-scratch engine learns from it.*

Rules: only pi-infer's own measurements; no numbers from the RT study. **Every speed figure comes from M9.** The figures below are M9's (blocks A and B, `m9-campaign`), except where a row names an earlier milestone. Depth 2048 is still to come. Nothing is public until the user says so (W13).

## The argument in three sentences

1. Generating text on a Pi 5 is limited by memory bandwidth, and reading the prompt is limited by compute, so the two need different optimisations and different thread counts.
2. A from-scratch Rust engine reaches 0.89x (1.7B) and 0.91x (0.6B) of llama.cpp's Q4_0 generation speed, because the weights have to come through the same memory bus either way.
3. Its answers are as good as llama.cpp's on the same files, checked with a rule fixed before the result was known. *(M8 passed.)*

## Sections

| # | Section | What it says | Evidence | State |
|---|---|---|---|---|
| 1 | The question | How close to the hardware's limits can inference on a small Arm board get, and what stops it? | - | write |
| 2 | Measuring the ceilings | Read bandwidth and SDOT peak, measured on the day, not taken from a datasheet | M9: SDOT 153.5 GOP/s per core, 612.9 on four; read 13.86 GB/s on one thread, 12.85 on four | ready |
| 3 | Decode hits the memory wall | Q4_0 is fastest on 2 threads in both engines; more cores make it slower | M9, 1.7B at T=2: 11.37 vs 12.73 tok/s; 84 % and 94 % of the read ceiling | ready |
| 4 | Prefill is a compute problem | Blocking keeps the weights in cache. The matrix products alone run at about half of the SDOT peak, but the whole prompt phase reaches only 32 % (1.7B Q8_0) and 19 % (0.6B Q4_0) at T=4, because attention and single-threaded steps take the rest | M9 profile, `docs/prefill-next.md` | ready |
| 5 | One thread count is wrong for both | The per-phase thread policy, and what it gains | M9 blocks A and B, T=1-4 | ready |
| 6 | What the profile led to | gate+up fusion with SwiGLU: 1.039x alone, 1.058x with all fusions; the other four at parity on their own | M6 fusion A/B | ready |
| 7 | Is it still the same model? | KLD, same-top-p, and perplexity within ±0.5 % | M4, M8: ratio 0.99994 [0.99940, 1.00046] Q8_0, 1.00074 [0.99960, 1.00184] Q4_0 | ready |
| 8 | What went wrong | See below | M4-M8 | ready to draft |
| 9 | Limits | One board, one model family, two quant types, one text, one llama.cpp tag | - | write |
| 10 | Reproduce it | `harness/repro.sh`, raw data, METHOD.md | - | M10 work |

## Section 8 candidates (the part other write-ups leave out)

- An accuracy rule that would have failed equal engines about 10 % of the time, and why it became an equivalence test before the data existed.
- A perplexity column that read 17.37 where the truth was 17.84, because the base file clamps its log-probabilities.
- A run stopped at 12 of 40 chunks that looked finished, because the phrase searched for is also in the table header.
- The Pi reaching 84 °C under hours of load with the fan at full speed, and pausing the process to keep it cool.

## Claims to be careful with

- **Q8_0 prefill at T=4 (1.64x) is not a fair headline.** llama.cpp drops from 59.6 to 42.8 tok/s between 3 and 4 threads, cause unknown. At each engine's best thread count it is 1.178x; at 1-3 threads pinfer is slower.
- **Q4_0 prefill is slower than llama.cpp's** (0.71x), and 0.6B Q4_0 is at 0.60x. Both belong in the main table, not in a footnote.
- **The decode gap** (about 10 %) is described as "how the cores share the bus". The profile fits that; it does not prove it.
- **Repacked against file-mapped weights at T >= 2** is still an open finding. State it as open.

## Figures

1. Roofline with both engines, decode and prefill.
2. Tokens per second against threads, decode and prefill side by side. This carries the main point.
3. Where the time goes: per-operation share for each phase.
4. Perplexity ratio with its interval inside the ±0.5 % band, one row per quant type.

## Decisions for the user at W13

- Public or private, and when.
- The headline number: decode ratio, or percentage of the memory ceiling. The second is steadier when llama.cpp changes.
- Whether to report the Q8_0 T=4 drop to llama.cpp before publishing. It would be a courtesy, and might explain the cause.
