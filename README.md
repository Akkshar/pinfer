# pi-infer

From-scratch transformer LLM inference in Rust for the Raspberry Pi 5 CPU (4× Cortex-A76, NEON + dotprod). It has a GGUF loader, BPE tokenizer, KV cache, sampling and hand-written NEON SDOT int8/int4 kernels.

It is benchmarked against llama.cpp on the same board, the same GGUF files and the same kernel. The benchmark covers:
- prompt and generation speed
- memory use
- accuracy against HF transformers and llama.cpp (logits, KLD, perplexity)
- a roofline built from measured memory-bandwidth and SDOT ceilings

**Status:** the engine runs Qwen3 GGUF files (Q8_0 and Q4_0) and is measured against llama.cpp at each milestone. The results campaign has run for prompt processing and short generation; generation after a long prompt is still to be measured. See [PLAN.md](PLAN.md) for the goal, method, schedule and risks.

## Results

Prefill of the 1.7B model, each engine at its best thread count, runs at 1.44× llama.cpp for Q8_0 and 0.85× for Q4_0. The Q8_0 ratio is 2.06× at four threads, but much of that is llama.cpp slowing down there; its best is at three threads. With one to three threads each, pinfer is ahead, at 1.07× to 1.13×.

With each engine at its best thread count, the other results are:

- Prefill of the 0.6B model: 0.97× in Q8_0 and 0.83× in Q4_0.
- Decode in Q4_0: 0.95× for the 0.6B model and 0.91× for the 1.7B model.
- Decode in Q8_0: 1.04× for the 0.6B model. It is 1.02× for the 1.7B model, which is under the three percent that [METHOD.md](docs/METHOD.md) counts as a gain. pinfer's best Q8_0 decode is at one thread; with two or more threads each, llama.cpp's median is higher.

pinfer's peak memory is higher in all four models, at 1.06× to 1.09× llama.cpp's.

The table is generated from raw data by `harness/report.py`, and the `claims` CI job recomputes the table and every ratio in this section.

<!-- results:begin (harness/report.py; do not edit) -->

**Part of the planned matrix only.** From `results-v2a` (complete), `results-v2b` (complete), N = 10 valid runs per cell; 96 of the 132 cells of the planned matrix have N ≥ 10. Still to be measured: tg128@d2048 at T=1, 2, 3. Not measured: tg128@d2048 at T=4. Four threads at depth 2048 were left out of this campaign for both engines, because pinfer broke the 75 °C gate there in the pilot. llama.cpp's four-thread runs passed that pilot and were faster than its three-thread runs for both formats, so the best thread count at depth 2048 is the best of 1 to 3, and that favours pinfer.

| Model | Quant | Test | pinfer tok/s (T) | llama.cpp tok/s (build, T) | Ratio, each at its best T [95 % CI] | Ratio at T=4 [95 % CI] | % of ceiling, pinfer / llama.cpp | Peak RSS MiB, pinfer / llama.cpp |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | Q8_0 | pp512 | 189.43 (4) | 195.34 (default, 4) | 0.970 [0.964, 0.973] | 0.970 [0.964, 0.973] | 27 % / 28 % | 1561 / 1438 |
| Qwen3-0.6B | Q8_0 | tg128 | 19.16 (1) | 18.48 (default, 2) | 1.037 [1.030, 1.040] | 0.926 [0.924, 0.929] | 88 % / 89 % | 1561 / 1438 |
| Qwen3-0.6B | Q4_0 | pp512 | 186.76 (4) | 224.64 (default, 4) | 0.831 [0.825, 0.837] | 0.831 [0.825, 0.837] | 27 % / 32 % | 844 / 796 |
| Qwen3-0.6B | Q4_0 | tg128 | 31.77 (2) | 33.40 (pthread, 2) | 0.951 [0.947, 0.954] | 0.827 [0.821, 0.829] | 82 % / 86 % | 844 / 796 |
| Qwen3-1.7B | Q8_0 | pp512 | 85.22 (4) | 58.98 (pthread, 3) | 1.445 [1.433, 1.447] | 2.063 [2.041, 2.083] | 39 % / 36 % | 4155 / 3875 |
| Qwen3-1.7B | Q8_0 | tg128 | 6.99 (1) | 6.88 (pthread, 1) | 1.016 [1.013, 1.035] | 0.920 [0.917, 0.922] | 93 % / 91 % | 4155 / 3875 |
| Qwen3-1.7B | Q4_0 | pp512 | 80.93 (4) | 94.68 (pthread, 4) | 0.855 [0.850, 0.860] | 0.855 [0.850, 0.860] | 37 % / 43 % | 2218 / 2085 |
| Qwen3-1.7B | Q4_0 | tg128 | 11.56 (2) | 12.73 (pthread, 2) | 0.908 [0.897, 0.915] | 0.878 [0.873, 0.880] | 85 % / 94 % | 2218 / 2085 |

Medians. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`). The ceiling is measured memory read bandwidth for tg and the measured SDOT peak for pp, at the same thread count. Every cell: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).

<!-- results:end -->

## Licence

MIT. No model weights or datasets are stored in this repository. Scripts download them at pinned revisions under their own licences.
