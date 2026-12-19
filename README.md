# pi-infer

From-scratch transformer LLM inference in Rust for the Raspberry Pi 5 CPU (4× Cortex-A76, NEON + dotprod). It has a GGUF loader, BPE tokenizer, KV cache, sampling and hand-written NEON SDOT int8/int4 kernels.

It is benchmarked against llama.cpp on the same board, the same GGUF files and the same kernel. The benchmark covers:
- prompt and generation speed
- memory use
- accuracy against HF transformers and llama.cpp (logits, KLD, perplexity)
- a roofline built from measured memory-bandwidth and SDOT ceilings

**Status: planning.** No code yet. See [PLAN.md](PLAN.md) for the goal, method, schedule and risks. The MVP is planned to end on 2027-03-18 (latest 2027-04-01).

## Results

Measured results will go here. The table is generated from raw data by `harness/report.py`, and CI recomputes every number in it.

| Model | Quant | Phase | Threads | pinfer tok/s | llama.cpp tok/s | Ratio [95 % CI] | % of ceiling | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — |

## Licence

MIT. No model weights or datasets are stored in this repository. Scripts download them at pinned revisions under their own licences.
