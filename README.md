# pi-infer

From-scratch transformer LLM inference in Rust for the Raspberry Pi 5 CPU (4× Cortex-A76, NEON + dotprod). It has a GGUF loader, BPE tokenizer, KV cache, sampling and hand-written NEON SDOT int8/int4 kernels.

It is benchmarked against llama.cpp on the same board, the same GGUF files and the same kernel. The benchmark covers:
- prompt and generation speed
- memory use
- accuracy against HF transformers and llama.cpp (logits, KLD, perplexity)
- a roofline built from measured memory-bandwidth and SDOT ceilings

**Status:** the engine runs Qwen3 GGUF files (Q8_0 and Q4_0) and is measured against llama.cpp at each milestone. The results campaign has run for prompt processing and short generation; generation after a long prompt is still to be measured. See [PLAN.md](PLAN.md) for the goal, method, schedule and risks.

## Results

Prefill of the 1.7B model, each engine at its best thread count, runs at 1.18× llama.cpp for Q8_0 and 0.71× for Q4_0. The Q8_0 ratio is 1.64× at four threads, but only because llama.cpp slows down there; its best is at three threads. With one to three threads each, pinfer is behind, at 0.932× to 0.965×.

With each engine at its best thread count, the other results are:

- Prefill of the 0.6B model: 0.696× in Q8_0 and 0.599× in Q4_0.
- Decode in Q4_0: 0.91× for the 0.6B model and 0.89× for the 1.7B model.
- Decode in Q8_0: 1.03× for the 0.6B model. It is also 1.03× for the 1.7B model, but just under the three percent that [METHOD.md](docs/METHOD.md) counts as a gain. pinfer's best Q8_0 decode is at one thread; with two or more threads each, pinfer is behind.

pinfer's peak memory is higher in all four models, at 1.06× to 1.09× llama.cpp's.

The table is generated from raw data by `harness/report.py`, and the `claims` CI job recomputes the table and every ratio in this section.

<!-- results:begin (harness/report.py; do not edit) -->

**Part of the planned matrix only.** From `results-v1a` (complete), `results-v1b` (complete), N = 10 valid runs per cell; 96 of the 144 cells of the planned matrix have N ≥ 10.

| Model | Quant | Test | pinfer tok/s (T) | llama.cpp tok/s (build, T) | Ratio, each at its best T [95 % CI] | Ratio at T=4 [95 % CI] | % of ceiling, pinfer / llama.cpp | Peak RSS MiB, pinfer / llama.cpp |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | Q8_0 | pp512 | 135.75 (4) | 195.01 (default, 4) | 0.696 [0.692, 0.700] | 0.696 [0.692, 0.700] | 20 % / 28 % | 1561 / 1438 |
| Qwen3-0.6B | Q8_0 | tg128 | 19.07 (1) | 18.47 (default, 2) | 1.033 [1.031, 1.033] | 0.884 [0.877, 0.888] | 88 % / 89 % | 1561 / 1438 |
| Qwen3-0.6B | Q4_0 | pp512 | 134.95 (4) | 225.32 (default, 4) | 0.599 [0.597, 0.600] | 0.599 [0.597, 0.600] | 19 % / 32 % | 844 / 796 |
| Qwen3-0.6B | Q4_0 | tg128 | 30.48 (2) | 33.46 (pthread, 2) | 0.911 [0.907, 0.915] | 0.770 [0.766, 0.774] | 79 % / 87 % | 844 / 796 |
| Qwen3-1.7B | Q8_0 | pp512 | 70.20 (4) | 59.61 (pthread, 3) | 1.178 [1.174, 1.180] | 1.639 [1.596, 1.678] | 32 % / 36 % | 4155 / 3875 |
| Qwen3-1.7B | Q8_0 | tg128 | 6.99 (1) | 6.79 (default, 1) | 1.029 [1.022, 1.033] | 0.911 [0.909, 0.913] | 93 % / 90 % | 4155 / 3875 |
| Qwen3-1.7B | Q4_0 | pp512 | 67.70 (4) | 94.95 (default, 4) | 0.713 [0.711, 0.715] | 0.713 [0.711, 0.715] | 31 % / 44 % | 2218 / 2086 |
| Qwen3-1.7B | Q4_0 | tg128 | 11.37 (2) | 12.73 (default, 2) | 0.893 [0.886, 0.897] | 0.859 [0.856, 0.861] | 84 % / 94 % | 2218 / 2086 |

Medians. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`). The ceiling is measured memory read bandwidth for tg and the measured SDOT peak for pp, at the same thread count. Every cell: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).

<!-- results:end -->

## Licence

MIT. No model weights or datasets are stored in this repository. Scripts download them at pinned revisions under their own licences.
