# pi-infer

From-scratch transformer LLM inference in Rust for the Raspberry Pi 5 CPU (4× Cortex-A76, NEON + dotprod). It has a GGUF loader, BPE tokenizer, KV cache, sampling and hand-written NEON SDOT int8/int4 kernels.

It is benchmarked against llama.cpp on the same board, the same GGUF files and the same kernel. The benchmark covers:
- prompt and generation speed
- memory use
- accuracy against HF transformers and llama.cpp (logits, KLD, perplexity)
- a roofline built from measured memory-bandwidth and SDOT ceilings

**Status:** the engine runs Qwen3 GGUF files (Q8_0 and Q4_0) and is measured against llama.cpp at each milestone. The full results campaign has not run yet. See [PLAN.md](PLAN.md) for the goal, method, schedule and risks.

## Results

Prefill of the 1.7B model, each engine at its best thread count, runs at 1.17× llama.cpp for Q8_0 and 0.71× for Q4_0. The Q8_0 ratio is 1.67× at four threads, but only because llama.cpp slows down there; its best is at three threads.

The table is generated from raw data by `harness/report.py`, and the `claims` CI job recomputes every number in this section.

<!-- results:begin (harness/report.py; do not edit) -->

**Part of the planned matrix only.** From `m7-prefill` (complete), N = 5 valid runs per cell; 0 of the 144 cells of the planned matrix have N ≥ 10.

| Model | Quant | Test | pinfer tok/s (T) | llama.cpp tok/s (build, T) | Ratio, each at its best T [95 % CI] | Ratio at T=4 [95 % CI] | % of ceiling, pinfer / llama.cpp | Peak RSS MB, pinfer / llama.cpp |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | Q8_0 | pp512 | 70.24 (4) | 59.80 (pthread, 3) | 1.175 [1.173, 1.178] | 1.669 [1.621, 1.703] | 32 % / 37 % | 4155 / 3874 |
| Qwen3-1.7B | Q4_0 | pp512 | 67.66 (4) | 94.80 (pthread, 4) | 0.714 [0.701, 0.716] | 0.714 [0.701, 0.716] | 31 % / 44 % | 2218 / 2085 |

Medians. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`). The ceiling is measured memory read bandwidth for tg and the measured SDOT peak for pp, at the same thread count. Every cell: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).

<!-- results:end -->

## Licence

MIT. No model weights or datasets are stored in this repository. Scripts download them at pinned revisions under their own licences.
