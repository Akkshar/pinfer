# M3 raw check outputs (2026-12-20)

Everything here was produced on the laptop (WSL2 Ubuntu 24.04, x86-64; Windows host for the lint and host-test logs). No Pi was used. The `.npy` golden files are not kept (they are large and cached by sha256); the manifests list the sha256 of every one.

## Results

All thresholds are PLAN.md section 4.6: NMSE = sum((got-ref)^2)/sum(ref^2) < 1e-6 at every position, identical top-1 at every position, identical greedy continuation.

| check | reference | engine input | prompts | logits NMSE max | top-1 | greedy | report |
|---|---|---|---|---:|---|---|---|
| Qwen3-0.6B | HF fp32 (full, eager attention) | `qwen3-0.6b-f32.gguf` | 8 (19-281 tokens) | 5.9e-11 | identical | 128/128 on all 8 | `ours/0.6b-f32-vs-hf.md` |
| Qwen3-1.7B | HF fp32 via "lean" mode (see below) | `qwen3-1.7b-bf16.gguf` | 4 (11-31 tokens) | 5.6e-11 | identical | 128/128 on all 4 | `ours/1.7b-bf16-vs-hf.md` |
| tiny random Qwen3 (CI) | HF fp32, in-memory model | F32 GGUF made by `make_tiny.py` | 4 | 4.3e-13 | identical | 16/16 | `ours/tiny-qwen3-report.md` |
| SmolLM2-135M Q8_0 (CI) | HF fp32 on the dequantised Q8_0 weights | `SmolLM2-135M-Q8_0.gguf` | 4 | 1.6e-10 | identical | 32/32 | `ours/smollm2-135m-q8_0-report.md` |

The per-layer table (embedding, each layer output, final norm) is in each report. Worst stage NMSE: 0.6B 8.7e-12, 1.7B 3.7e-12.

## The 1.7B reference uses "lean" mode

WSL is capped at 6 GB RAM (user's `.wslconfig`, left alone) and the fp32 Qwen3-1.7B is 8.1 GB. `reference.py --lean` keeps the bf16 weights and upcasts each weight matrix to fp32 right before its matmul. bf16 to fp32 is exact, so this is the same arithmetic. Checked on 0.6B (`ours/0.6b-lean-vs-full.md`): full and lean give bit-identical hidden states and greedy tokens on all 8 prompts, and bit-identical logits on 7 of 8; the eighth (long-repetitive) differs by NMSE 1.4e-15 (the LM head is multiplied in row chunks). There is no 1.7B F32 GGUF; `qwen3-1.7b-bf16.gguf` carries the same numbers (also exact).

## Models (sha256 in `models/MODELS.toml`)

* `qwen3-0.6b-f32.gguf` 783a7541cd8b9d65..., `qwen3-1.7b-bf16.gguf` 7b147f8d7b909659...
* HF Qwen/Qwen3-0.6B at c1899de2..., Qwen/Qwen3-1.7B at 70d244cc... (every file hashed and checked by `reference.py`; manifests under `golden/`)
* SmolLM2-135M Q8_0: ggml-org/SmolLM2-135M-GGUF at 1076b85d...; config and tokenizer: HuggingFaceTB/SmolLM2-135M at 93efa2f0...

## SmolLM2 weights check

`ours/smollm2-weights-check.json`: the dequantised, un-permuted (llama q/k) Q8_0 weights vs the original bf16 checkpoint: 272 tensors, worst relative RMS error 7.0e-3 (Q8_0 rounding; a wrong permutation would give ~1). The greedy text is coherent English ("Q: What is the capital of France?\nA:" continues " Paris.").

## Speed of the reference (not a benchmark; scalar f32 on this laptop, 20 threads)

0.6B f32: 128 greedy tokens in about 20 s per prompt (6 tok/s). 1.7B bf16: about 44 s (3 tok/s). Whole dump: 196 s and 194 s.

## Lint and tests

* `fmt-check.log`: `cargo fmt --all --check` clean.
* `clippy-x86.log`, `clippy-aarch64-musl.log`: `cargo clippy --workspace --all-targets --locked -- -D warnings` clean on both targets.
* `test-host.log`: `cargo test --workspace --locked` on the Windows host, all pass (golden test skips there: no fixtures).
* `ours/logs/test-x86-wsl.log`, `golden-native.log`, `golden-native-scalar.log`: WSL x86, golden test on both fixtures with the default ISA and `PINFER_ISA=scalar`.
* `ours/logs/qemu-golden-tiny.log`, `qemu-a76.log`, `qemu-a76-scalar.log`: `qemu-aarch64 -cpu cortex-a76`, aarch64-unknown-linux-musl; the workspace tests plus the golden test on both fixtures, with the default ISA (5 m 40 s) and with `PINFER_ISA=scalar` (5 m 36 s); all pass. The SmolLM2 case alone is about 320 s under QEMU, so the CI scalar run is limited to the tiny model (`PINFER_GOLDEN_CASES=tiny-qwen3`) to keep that job short.
* `ours/logs/pytest-m3.log`: harness tests (`test_m3.py`).
