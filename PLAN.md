# pi-infer: plan

From-scratch transformer LLM inference in Rust for the Raspberry Pi 5 CPU (4× Cortex-A76, NEON + dotprod), benchmarked against llama.cpp on the same board, the same model files and the same kernel.

Written 2026-12-17 by the planning session. The user's decisions were added 2026-12-19 (§9.2). Week 1 starts **Fri 2026-12-18**. Each week runs Fri–Thu.
The budget is **~7 h/week**, cost zero. Status: planning only. No code yet, and nothing has changed on the Pi.

Contents:
1. Goal and done-state
2. Prior art and differentiator
3. Architecture and technology choices
4. Measurement method
5. Test strategy and CI
6. Schedule
7. Hardware and Pi time
8. Publication
9. Risks and open questions

Appendix: the facts this plan rests on.

---

## 1. Goal and done-state

### Goal

Build a small inference engine, **pinfer**, written from first principles. It loads GGUF models of the Qwen3 family, runs them on the Pi 5 CPU with hand-written NEON SDOT int8/int4 kernels, and matches llama.cpp's accuracy on the same file. It should come close to, or beat, llama.cpp's speed. Every number is explained by a roofline built from ceilings measured on the board.

The project must answer three questions with data:

1. **How close can decode get to the memory ceiling?**
   Decode is memory-bound. llama.cpp already reaches 84–86 % of the measured read bandwidth on a Pi 5 ([Arm LP](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/)). Parity there is the realistic goal.
2. **How far below the SDOT compute peak is prefill, and why?**
   Prefill is compute-bound. Nobody has published a prefill roofline for the A76, and this is where the headroom is.
3. **What does each design choice buy, measured per op?**
   The choices are the repack layout, fusion, thread count per phase, and pinning.

### Done-state (MVP, end of W13 = Thu 2027-03-18; latest with buffer Thu 2027-04-01)

| # | Done when | Checked by |
|---|---|---|
| D1 | `pinfer run` generates text on the Pi from Qwen3-0.6B and Qwen3-1.7B GGUF files in Q8_0, Q4_0 and F16/BF16/F32. | A CLI smoke test on the Pi. A greedy continuation matches the stored golden output. |
| D2 | The f32 path matches HF transformers fp32: logit NMSE < 1e-6 at every position, identical top-1, and an identical 128-token greedy continuation (0.6B and 1.7B). | `harness/compare.py` against golden `.npy` files, with provenance. |
| D3 | The quantised paths match llama.cpp on the same file. KLD between the engines and same-top-p meet the frozen gate (§4.6). Wikitext-2 PPL is equivalent within ±0.5 % (paired bootstrap, §4.6). | `pinfer eval` + `llama-perplexity` logs in `data/raw/`. |
| D4 | Results campaign v1 is complete. Both engines × 2 models × 2 quants × T=1..4 × pp512/tg128/tg@2048. N=10 valid runs per cell, interleaved, with throttle gates. | Campaign manifest. The validity report shows ≤ 10 % reruns. |
| D5 | The roofline is built from ceilings measured that day: decode as % of measured read bandwidth, prefill as % of measured SDOT peak, plus a per-op breakdown for pinfer. | `docs/ROOFLINE.md`, generated figures. |
| D6 | The README results table is generated from raw data, and CI recomputes every number in it. | The `claims` CI job. |
| D7 | Write-up #1 (METHOD + results + lessons) with real numbers. | The files exist. The user has reviewed them. |

**Performance targets.**

| Phase | Floor | Target |
|---|---|---|
| Decode (tg128) | ≥ 0.80× llama.cpp at each engine's best thread count, and ≥ 80 % of measured read bandwidth | ≥ 0.95× |
| Prefill (pp512, T=4) | ≥ 0.60× llama.cpp | ≥ 0.90× (≥ 1.0× is the stretch) |

The targets are goals, not done-gates. If a floor is missed, the MVP still ships with honest numbers and a per-op profile that explains the gap, and the buffer weeks go to closing it. Correctness gates D2 and D3 are hard: no speed number is published from a path that fails them.

---

## 2. Prior art and differentiator

### What exists (checked 2026-12-17)

| Work | What it does | What it doesn't do |
|---|---|---|
| **llama.cpp** b13385 / v1.2.0, 2026-12-16 ([releases](https://github.com/ggml-org/llama.cpp/releases)) | The baseline. Online repacking replaced the Q4_0_4_4 files ([PR #10446](https://github.com/ggml-org/llama.cpp/pull/10446)). On dotprod-only cores, Q4_0/Q8_0/IQ4_NL use 4x4 interleaving and Q4_K/Q5_K/Q6_K use 8x4 ([repack.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/repack.cpp)). The dotprod Q4_K GEMM for the Pi 5 gives pp 1.5×, tg 0.97–0.99× ([PR #17494](https://github.com/ggml-org/llama.cpp/pull/17494)). | **No ARM repack for Q2_K, Q3_K or IQ4_XS.** The default OpenMP build ignores `--cpu-mask` ([PR #8672](https://github.com/ggml-org/llama.cpp/pull/8672)). The spin barrier collapses when oversubscribed on a Pi 5 ([draft PR #13079](https://github.com/ggml-org/llama.cpp/pull/13079)). |
| **KleidiAI** ([repo](https://github.com/ARM-software/kleidiai), Apache-2.0) | Arm's micro-kernels (qsi4c32p ≈ Q4_0, qsi8cxp). Used in llama.cpp (off by default), ExecuTorch, XNNPACK, ORT and MNN ([llama.cpp kernels.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/kleidiai/kernels.cpp)). | No rigorous Pi 5 on/off comparison has been published. |
| **Arm Learning Path "LLM decode roofline"** (updated 2026-11-17, [link](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/)) and [edge-llm-memory-wall](https://github.com/manunicholasjacob/edge-llm-memory-wall) | Pi 5 decode roofline: decode tok/s = 11.82 GB/s ÷ bytes/token (R² 0.9996), 84–86 % of the 13.8 GB/s read ceiling. Decode is best at 2 threads; 4 threads are ~19 % slower. Bandwidth was measured at 1/2/4 threads ([measure-bandwidth](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/)). | **Decode only.** No prefill or compute roofline, no per-op breakdown, no engine of its own. |
| **rpi-llm** ([repo](https://github.com/joeferner/rpi-llm)) | Bare-metal Rust, Q8_0, 4-row sdot on the Pi 5. Reports pp 284 / tg 30.1 vs llama.cpp 261 / 25.2 on its model. | No PPL/KLD check, no roofline, one quant type, bare metal (not Linux). |
| **candle** aarch64 repack ([PR #3697](https://github.com/huggingface/candle/pull/3697), 2026-09-21) | sdot/smmla repack for Q4_0x4 and K-quants in a Rust framework. | Benchmarked only on GB10. No Pi 5 or A76 data. |
| **quill** ([repo](https://github.com/BlinkingSun/quill)), **geistlib** ([site](https://geisten.net/)) | quill: Rust NVFP4 across 4 Pis, with PPL vs llama.cpp. geistlib: C engine, decode +4–28 %, prefill −33…+30 % vs llama.cpp. | No measured roofline. Different formats (quill), or no accuracy evidence published (geistlib). |
| **crabml** ([repo](https://github.com/crabml/crabml)), **lm.rs** ([repo](https://github.com/samuel-vitorino/lm.rs)), **mistral.rs** ([repo](https://github.com/EricLBuehler/mistral.rs)) | Rust engines. crabml has NEON Q8_0/Q4_x; lm.rs has no SIMD. | No Pi 5 numbers; crabml is stale. |
| **llama2.c runq.c** ([repo](https://github.com/karpathy/llama2.c)), **calm** ([repo](https://github.com/zeux/calm), archived) | Teaching engines. | Int8 without NEON (runq.c); calm is GPU-only. |
| **Low-bit LUT kernels**: [T-MAC](https://github.com/microsoft/T-MAC), [bitnet.cpp](https://github.com/microsoft/BitNet); others: [tinyBLAS](https://justine.lol/matmul), [mllm](https://github.com/UbiquitousLearning/mllm), [PowerInfer-2](https://arxiv.org/abs/2406.06282) | LUT/TBL kernels for 1–4-bit weights; mobile engines. | Not on the A76 with identical-file accuracy checks. |
| **Published llama.cpp numbers on the Pi 5** (pp512 / tg128, 4T unless noted) | Qwen2.5-0.5B Q4_0: 289.9 / 27.3 (2T tg 33.8) ([disc #30069](https://github.com/ggml-org/llama.cpp/discussions/30069)). Llama-3.2-1B Q4_0: 86.8 / 12.4 ([NYU edge leaderboard](https://huggingface.co/spaces/nyunai/edge-llm-leaderboard/tree/main/dataset)). Qwen3-0.6B Q4_K_M: 122.5 / 25.1 ([syaffers](https://syaffers.xyz/posts/llms-on-mobile-cpu/)). Llama-3.2-1B Q4_K_M: 72.9 / 10.8 ([edge-ai-study](https://github.com/davidscarth/edge-ai-study/blob/main/RASPI5.md)). `OMP_WAIT_POLICY=active` gives +7.8 % tg ([issue #26484](https://github.com/ggml-org/llama.cpp/issues/26484)). | These are sanity anchors for our baseline, not comparisons: different builds, boards and cooling. |

### Differentiator (what nobody has published)

1. **A prefill compute roofline on the A76.** It puts SDOT peak (measured, not datasheet), arithmetic intensity per op and a per-op time breakdown side by side for both engines.
   Back-of-envelope: Llama-3.2-1B pp512 at 87 tok/s is roughly 35 % of the 614 GOP/s SDOT peak. If that holds, prefill has 2–3× of paper headroom while decode has about 15 %.
2. **Speed and accuracy on identical GGUF files.** Both engines run the same bytes (sha256-pinned), and every speed claim is paired with KLD and same-top-p against the same F16 base. Other Pi 5 engines (rpi-llm, geistlib) publish speed without this.
3. **Thread policy per phase, explained by bandwidth.** On the Pi 5, 4 threads get *less* DRAM read bandwidth than 1–2 (13.8 / 12.6 / 10.7 GB/s at 1/2/4 T). Decode wants ~2 threads and prefill wants 4.
   llama.cpp already has `-t`/`-tb` but defaults both to all cores. The contribution is the measured policy, the mechanism (bandwidth contention, shown with PMU bus-access counts), and a suggested default.
4. **Measured DRAM bytes per token.** PMU bus-access/L3-refill counts for both engines are validated against a known-traffic kernel. This checks the roofline's "bytes per token" model instead of assuming it.
5. **(Stretch) Kernels llama.cpp lacks on dotprod-only cores**: Q3_K, Q2_K, IQ4_XS. These are upstreamable. LUT (TBL) vs SDOT for 2–3-bit weights is a further option.

---

## 3. Architecture and technology choices

### 3.1 Language: Rust (stable), with inline asm as an escape hatch

**Why:**
- The NEON intrinsics we need are stable in Rust 1.99. Probed on the laptop:
  - `vdotq_s32` and `vdotq_laneq_s32` compile to `sdot`;
  - `vfmaq_f16` / `float16x8_t` compile to `fmla .8h`;
  - `vcvt_f32_f16` compiles to `fcvtl`.
- `vmmlaq_s32` (i8mm) is still unstable, but the Pi has no i8mm, so it doesn't matter.
- Safe parsing of untrusted GGUF files, plus `cargo test`, proptest, cargo-fuzz and criterion.
- Rust is what the author's other projects use.
- Static `aarch64-unknown-linux-musl` cross-builds from Windows with `rust-lld` (the jitterboard pattern). **Nothing gets installed on the Pi.**
- The S5 CUDA stretch goes through `cudarc` + NVRTC, so it needs no nvcc or MSVC host compiler.

**Rejected:**
- **C (llama2.c style).** Faster bring-up, but manual memory safety on untrusted input, no test infrastructure, and it would look like another llama2.c fork.
- **C++.** Nothing gained over Rust here.
- **Zig.** Generic `@Vector` with no direct, stable path to `sdot` by-element.
- **Asm-only kernels.** Hard to maintain. Inline `asm!` is allowed for one micro-kernel if `cargo asm` shows spills that intrinsics can't fix.

**What "from scratch" means:**
- Ours: the GGUF parser, tokenizer, model, kernels, thread pool, sampler and benchmark tools.
- Allowed utility crates: `memmap2`, `half`, `libc` (affinity, futex, `perf_event_open`), `fancy-regex` (pre-tokeniser), `serde`/`serde_json`/`toml`, `clap`, `sha2`, and dev-only `proptest`/`criterion`.
- Not allowed: any tensor/ML/BLAS crate (candle, burn, ndarray, gemm, matrixmultiply, ggml or KleidiAI bindings).

### 3.2 Target CPU: confirmed features

The CPU is a Cortex-A76 r4p1 (part 0xd0b). `/proc/cpuinfo` features: `fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp`.

- **No `i8mm`, no `bf16`, no `sve`**, as expected: these are Armv8.6/v9 features and the A76 is Armv8.2.
- So the int8 path is SDOT (vector and by-element), and the half-precision path is FP16 FMLA. No SMMLA/BFDOT.

Peaks from the [Cortex-A76 SWOG](https://github.com/azhirnov/cpu-gpu-arch/blob/main/pdf/arm-cortex_a76_software_optimization_guide.pdf). M1 re-measures them.

| Instruction | Throughput | Latency | Accumulators to saturate |
|---|---|---|---|
| SDOT | 2/cycle | 2 | ≥ 4 independent |
| FMLA | 2/cycle | 4 | ≥ 8 |

- Loads: 2×128-bit per cycle.
- At 4 cores × 2.4 GHz: FP32 153.6 GFLOP/s, FP16 307.2, INT8 **614.4 GOP/s**.

Caches: L1d 64 KiB, L2 512 KiB per core, L3 2 MiB shared, 64 B lines. Pages are 16 KiB; there is no THP or hugetlbfs.

### 3.3 Model format: GGUF (same bytes for both engines)

- **Chosen: GGUF v3** ([spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)): mmap, metadata KV, tensor table, 32-byte alignment. It carries the tokenizer (`tokenizer.ggml.*`) and the quant formats, and llama.cpp runs the same file. That makes "identical file" comparisons possible.
- **Tensor types:**
  - MVP: F32, F16, BF16 (reference paths), **Q8_0** and **Q4_0** (32-element blocks, fp16 scale, symmetric).
  - Stretch: Q4_K and Q6_K (S1); maybe Q3_K/IQ4_XS (optional upstream work).
- **Rejected as primary: safetensors** ([spec](https://github.com/huggingface/safetensors)). HF checkpoints are bf16 with no quant format. An own quantiser means llama.cpp would run different weights, which breaks the identical-file comparison. Safetensors is used only on the laptop by the HF reference.
- **Rejected for the MVP:**
  - K-quants: super-blocks, more code (S1);
  - AWQ/GPTQ: need calibration and produce different files;
  - an own format: not comparable.
- **How files are made.** All GGUFs are converted by us, not downloaded pre-quantised:
  1. Download HF safetensors at a **pinned revision**.
  2. Run llama.cpp's `convert_hf_to_gguf.py` **at tag b13385** to get F32/BF16/F16.
  3. Run `llama-quantize --pure` (every matrix the same type) to get Q8_0 and Q4_0. The default mix (Q4_K_M) comes later for S1.

  Every file's sha256 goes in `models/MODELS.toml`. The metadata and sizes are cross-checked against the ggml-org uploads. Conversion runs in WSL (gcc 13.3) on an x86 build of llama.cpp at the same tag, and the files are copied to the Pi over the wire.

### 3.4 Models and licences

| Role | Model | Why | Licence |
|---|---|---|---|
| CI fixture | **Seeded random tiny Qwen3** (2 layers, hidden 64, real Qwen3 tokenizer), generated by our script with transformers | Exercises every Qwen3 op (GQA, QK-norm, tied head) in seconds. The weights are ours. | Weights: ours (MIT). Tokenizer files: Apache-2.0, downloaded in CI and not committed. |
| CI fixture (real weights) | **SmolLM2-135M** Q8_0 (145 MB, [ggml-org](https://huggingface.co/ggml-org/SmolLM2-135M-GGUF/tree/main)) | Llama architecture with GPT-2-style BPE. Real logits, so top-1 tests mean something. Cached in CI. | Apache-2.0, ungated |
| Dev | **Qwen3-0.6B** ([HF](https://huggingface.co/Qwen/Qwen3-0.6B)): 28 layers, hidden 1024, 16/8 heads, head_dim 128, QK-norm, tied, θ = 1e6, vocab 151,936 | Fast iteration, fp32 golden fits easily (~2.4 GB) | Apache-2.0, ungated |
| **Primary** | **Qwen3-1.7B** ([config](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json)): 28 layers, hidden 2048, 16/8 heads, head_dim 128, tied. ggml-org sizes: Q8_0 2.17 GB, F16 4.07 GB, Q4_K_M 1.28 GB ([files](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/tree/main)) | Big enough to be memory-bound like real use, small enough for F16 and the KLD base to fit in 8 GB. Same architecture as the dev model. | Apache-2.0, ungated |
| Stretch (big) | Qwen3-4B Q4_0 ([files](https://huggingface.co/ggml-org/Qwen3-4B-GGUF/tree/main)): 36 layers, 2560 hidden. F16 is 8.05 GB and does not fit, so the KLD base is computed on the laptop. | Shows scaling | Apache-2.0 |
| Stretch (twist) | Qwen3.5-0.8B/2B ([HF](https://huggingface.co/Qwen/Qwen3.5-0.8B)): hybrid of 3 Gated DeltaNet + 1 gated attention blocks, vocab 248,320 | A second architecture with linear attention: new kernels, and a new roofline (state reads instead of KV reads) | Apache-2.0, ungated (transformers ≥ 5.2) |

**Rejected:**
- **Llama-3.2-1B/3B** ([HF](https://huggingface.co/meta-llama/Llama-3.2-1B)): gated (manual approval, and HF tokens are not passed to fork PRs in CI). The community licence requires "Built with Llama" notices and Llama-prefixed names for derivatives. It also has the most published Pi numbers, which is the only argument for it.
- **Gemma 3 270M/1B**: gated, Gemma Terms.
- **Gemma 4 E2B**: Apache-2.0, but its architecture (per-layer embeddings, KV sharing, sliding window) is too exotic for the MVP, and Q8_0 is 4.97 GB.
- **stories260K/15M** (MIT): would need the SentencePiece tokenizer as well as BPE. Kept as an option, not a fixture.

**Licence handling.** No model weights are committed or redistributed. Scripts download and convert at the pinned revisions. Apache-2.0 notices are kept where we ship derived test fixtures. WikiText-2 has an inconsistent licence (CC BY-SA, [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)), so it is downloaded at run time and never committed.

### 3.5 Engine design

**Workspace crates** (layout in §8):
- `pinfer-gguf` (parser + block formats)
- `pinfer-tok` (tokenizer)
- `pinfer-kernels` (scalar reference + NEON)
- `pinfer-pool` (threads)
- `pinfer-model` (arch configs, weights/repack, KV cache, forward, profiler)
- `pinfer-sample`
- `pinfer-cli` (the `pinfer` binary)
- `pinfer-lab` (Pi-side campaign runner, measurement wrapper, thermal logger, lock)
- `tools/membw`, `tools/peakops`
- (S5) `pinfer-cuda`

**Data path:**
- **Loading.** mmap the GGUF and validate every offset and size against the file length. At load time, **repack** quantised matrices into our interleaved layout in 64-byte-aligned anonymous memory, then drop the file mapping so resident memory is about one weight copy. llama.cpp's online repack can hold an extra copy ([pi5-llamacpp-formats](https://github.com/coreyfro/pi5-llamacpp-formats)); we measure both.
- **Activations.** Quantised per 32-element block to Q8_0 (scale fp16→f32), the same scheme llama.cpp uses for `q4_0·q8_0` and `q8_0·q8_0`. The numerics are then comparable and differences come from accumulation order and rounding only.
- **Decode GEMV.** Rows are interleaved by 4 so one activation block load feeds 4 rows. `vdotq_laneq_s32` (by-element) is used where it saves loads, with ≥ 4 independent accumulators and the Q4_0 nibble unpack folded into the −8 offset. Threads take a static, contiguous partition of output rows.
- **Prefill GEMM.** Packed activation panels × repacked weight panels, an SDOT by-element micro-kernel with the tile sized from register count (32 V-registers), and cache blocking for L1 64 KiB / L2 512 KiB. Threads partition 2-D tiles. The shapes are tuned in M7, not guessed here.
- **Attention.** The KV cache is **f16** (llama.cpp's default `-ctk f16 -ctv f16`), laid out `[layer][kv_head][pos][head_dim]`. (Until campaign v3 the position came before the head; see [prefill-ab.md](docs/prefill-ab.md).)
  - Decode: per-head dot products in f32 over `fcvtl`-widened f16 keys, with online softmax.
  - Prefill: tiled causal attention.
  - GQA 16/8 shares each KV head between 2 query heads.
  - The Qwen3 specifics are handled per architecture and checked per layer by the golden harness: QK-norm (per-head RMSNorm before RoPE), NeoX-style RoPE, θ = 1e6 and the tied LM head.
- **Fusions** (each measured before/after in M6):
  - RMSNorm + activation quantise
  - QKV as one concatenated matvec
  - gate+up with SwiGLU
  - RoPE + KV write
  - LM head with streaming top-k for greedy sampling
- **Threads.** The A76 cluster has 4 identical cores (no big.LITTLE), so "big-core pinning" means pinning one worker per core with `sched_setaffinity`.
  - Persistent workers with a **spin-then-futex barrier**. The spin limit is tuned; the futex fallback avoids llama.cpp's oversubscription collapse.
  - The thread count is set separately per phase (`--threads-decode`, `--threads-prefill`).
  - Default CPU sets: T=1 → {3}; T=2 → {2,3}; T=3 → {1,2,3}; T=4 → {0..3}. CPU0 is last because all eth0 interrupts land on CPU0 (measured in another project on this Pi).
  - No SCHED_FIFO (non-default, and llama.cpp runs at nice 0).
- **Dispatch.** `is_aarch64_feature_detected!("dotprod")` selects NEON, otherwise scalar. `PINFER_ISA=scalar|dotprod` forces a path in tests. There is no i8mm path in the MVP, so CI on i8mm-capable runners still runs the A76 code.
- **Profiler** (feature `prof`). Per-op, per-layer timers from `cntvct_el0` (54 MHz on the Pi 5, about 18.5 ns resolution, so ops are timed in aggregate per token), plus bytes and ops per op from the model shapes. This gives achieved GB/s and GOP/s per op.
- **Sampling.** Greedy, temperature, top-k, top-p, min-p, with a seeded RNG. Semantics match llama.cpp's samplers where they overlap. Unit tests run against a Python reference on fixed logits.
- **Tokenizer.** Byte-level BPE built from GGUF `tokenizer.ggml.tokens/merges/token_type`, with the Qwen2 pre-tokeniser regex. That regex uses a `\s+(?!\S)` look-ahead, so it needs `fancy-regex` or a hand-written splitter. Special tokens are supported, and the Qwen3 chat template is hard-coded for `pinfer run` only; benchmarks feed raw token IDs.

### 3.6 Build and deploy

- Cross-build on Windows: `cargo build --release --target aarch64-unknown-linux-musl`, with `linker = "rust-lld"` in `.cargo/config.toml` (the jitterboard pattern) and `-C target-cpu=cortex-a76`. Then `scp` to `~/pi-infer/bin/` on the Pi.
- musl's allocator is slow, but there is no allocation in the hot loop (all buffers are pre-allocated). M5 runs one glibc-vs-musl check (`aarch64-unknown-linux-gnu`, linked with WSL's `aarch64-linux-gnu-gcc` 13.3); if the difference is above noise, switch to glibc.
- The Pi has no internet on the wire. Everything arrives by `scp`, including llama.cpp sources and model files.

### 3.7 Baseline: llama.cpp, pinned

- **Tag b13385** (v1.2.0, 2026-12-16), built **natively on the Pi** with the installed gcc 13.3 + cmake: `-DCMAKE_BUILD_TYPE=Release`, `GGML_NATIVE=ON` (`-mcpu=native`). The source tarball comes over scp, nothing is installed system-wide, and the builds live in `~/pi-infer/llama.cpp/`.
- **Two builds:**
  - **default** (OpenMP; pinned through `OMP_PROC_BIND=close OMP_PLACES=cores` / `GOMP_CPU_AFFINITY` to the same CPU sets as pinfer, `OMP_WAIT_POLICY` recorded);
  - **pthread** (`-DGGML_OPENMP=OFF`, pinned with `--cpu-mask` + `--cpu-strict 1`, default `--poll 50`).
- Both are reported. The headline comparison uses **the faster llama.cpp build per cell**.
- **Optional third build:** `-DGGML_CPU_KLEIDIAI=ON` (dotprod paths are Q4_0/Q8_0 only). It needs the KleidiAI sources fetched on the laptop for an offline FetchContent. Low cost and good evidence.
- **Fairness rules:**
  - identical GGUF bytes;
  - the same thread counts and CPU sets;
  - best thread count per phase for **both** engines;
  - `-fa` set explicitly and recorded;
  - KV type f16 in both;
  - the same prompt tokens;
  - load time excluded from tok/s and reported separately.
- The tag is frozen through the MVP. At W12 we note whether a newer tag changes the baseline (one extra cell), but the headline stays on the frozen tag.

### 3.8 Benchmark kernel: non-RT PREEMPT with 16K pages (`Image-6.12.105-preempt-v2+`)

**Decision.** Benchmark on the existing **`preempt-v2`** kernel: rpi-6.12.y, the same source and config as the installed PREEMPT_RT kernels but `CONFIG_PREEMPT=y`, 16K pages, HZ 250. It is installed and needs no build.

**Why not PREEMPT_RT (the current default, rt-v2):**
- Nobody deploys LLM inference on RT.
- Threaded IRQs and sleeping spinlocks change futex and barrier behaviour, which is a confound for a thread-pool comparison.
- Published Pi 5 llama.cpp numbers all come from Raspberry Pi OS's own 2712 kernel (SMP PREEMPT, 16K pages), for example disc #30069 on 6.12.93+rpt-rpi-2712. preempt-v2 is the closest thing on this disk.

**Why not stock Ubuntu 6.8 raspi:** 4K pages (unlike Raspberry Pi OS), an older kernel and a different config. It is useful only as an ablation.

**Coordination.** Two other projects use the same Pi, and a shared non-RT "lab kernel" is proposed for all three.
- If that kernel is built from rpi-6.12.y with bcm2712 defaults (**PREEMPT, 16K pages**, cpufreq `performance` available, PMU exposed), pinfer **uses it instead** and no reboot is needed just for pinfer.
- If the shared kernel ends up being stock Ubuntu 6.8 (4K pages), pinfer still prefers preempt-v2 for campaign weeks (a reboot under the lock, with the user's OK).
- Either way, **one kernel is frozen from the M1 baseline through the M9 campaign**. A kernel change means re-running the ceilings and baseline (~3 Pi-hours).
- Development runs (M3–M8) can use whatever kernel is booted; only campaign numbers are claims.

**Stretch S3 ablation:** rt-v2 vs preempt-v2 vs stock Ubuntu 6.8 (4K pages) vs NUMA emulation (`numa=fake=8` on the cmdline).
- The bootloader dates from 2024-09-23, before the release that turned NUMA emulation on by default; `numactl` shows 1 node today.
- An EEPROM update (SDRAM tuning) is **not** planned: it needs the user's explicit OK and would shift every number.

**W2 outcome (2026-12-21): the shared lab kernel qualifies and is frozen.** The baseline (`campaigns/baseline-v1.toml`, both sessions on one boot) ran on **K-lab `6.12.105-lab+`** (`#1 SMP PREEMPT Sat Dec 19 18:29:49 UTC 2026`). Checked on the Pi:
- `CONFIG_PREEMPT=y`, `CONFIG_ARM64_16K_PAGES=y` (`getconf PAGESIZE` 16384), `CONFIG_HZ=250`, no THP.
- PMU exposed (`CONFIG_HW_PERF_EVENTS=y`, `perf_event_paranoid` 2). `performance` is available and the bench mode helper sets it.
- BTF is on, for another project.

This is the kernel from M1 through M9; changing it means re-running the ceilings and the baseline. The facts behind the S3 bullets above have changed since the 2026-12-17 probe:
- The bootloader and firmware are now **2026-12-02** (`8f766213`).
- The firmware puts `numa=fake=8` on the cmdline, so `numactl` shows **8 nodes**.
- `config.txt` has `temp_limit=85` (§4.3); its sha256 is `4997de6c…`.

All of this is recorded in `data/raw/baseline-v1/env/`.

---

## 4. Measurement method

### 4.1 What is measured

| Quantity | Definition | Tool |
|---|---|---|
| **pp N** (prompt tok/s) | Process N prompt tokens (N=512, ubatch 512) from an empty context; tok/s = N ÷ wall time. Logits for the last token only. Same as `llama-bench -p 512`. | `pinfer bench`, `llama-bench -o jsonl` |
| **tg N** (generation tok/s) | Decode N tokens one at a time from depth d (d=0 and d=2048), fixed token IDs, sampling excluded. Same as `llama-bench -n 128 -d d`. Sampling cost is reported separately. | same |
| Load time | exec → first token ready, with a warm page cache. Cold-cache load once per campaign. | `pinfer-measure` |
| Memory | Peak RSS (VmHWM, `ru_maxrss`), and anon vs file RSS from `/proc/pid/statm` sampled every 50 ms (M1: statm instead of `smaps_rollup`, cheaper per sample) | `pinfer-measure` (fork/exec wrapper, works for both engines) |
| PMU | cycles, instructions, BUS_ACCESS (0x19), L2D/L3D refills, via `perf_event_open` on the child (inherited, user-space only; `perf_event_paranoid=2` allows this) | `pinfer-measure` |
| DRAM bytes/token | (bus accesses or L3 refills × 64 B) ÷ tokens. **Calibrated in M1** against `membw`, whose traffic is known. | derived |
| Ceilings | Read-only / copy / triad bandwidth, NEON, T=1..4, working sets 16 KiB → 1 GiB (L1/L2/L3/DRAM plateaus); SDOT (vector and by-element), FMLA f32/f16 peak throughput, T=1..4 | `tools/membw`, `tools/peakops` |
| Correctness | Logit NMSE and top-1 vs HF fp32; KLD, same-top-p and PPL vs llama.cpp on the same file and the same F16 base | `harness/compare.py`, `pinfer eval`, `llama-perplexity` |
| Environment | Temperature, `get_throttled`, `measure_clock arm`, fan rpm, `rpi_volt` lcrit alarm at 1 Hz; governor; loadavg; process snapshot | `pinfer-lab` thermal logger |

### 4.2 Roofline

- **Decode.** Ceiling tok/s(T) = measured read bandwidth(T) ÷ bytes per token.
  - Bytes per token = all matrix bytes read (including the tied LM head; the embedding lookup reads one row) + KV bytes at depth d (2 × layers × kv_heads × head_dim × d × 2 B).
  - Efficiency = achieved ÷ ceiling, for both engines, with PMU-measured bytes per token as a check on the model.
  - Estimate for Qwen3-1.7B Q4_0 (~1.1–1.2 GB per token, to be measured): ~10–12 tok/s ceiling at 11.8–13.8 GB/s.
- **Prefill.**
  - Ops per token ≈ 2 × (matrix parameters excluding the LM head) + attention terms.
  - Ceiling = min(measured SDOT peak, AI × bandwidth).
  - Report % of measured peak per engine and **per op** for pinfer (GEMM, attention, norm/rope/act, quantise, sync).
  - Estimate: ~3.4 GOP per token for 1.7B, so ~180 tok/s at the 614 GOP/s paper peak.
- **Figure:** a log-log roofline with the measured L1/L2/L3/DRAM ceilings, SDOT and FMLA roofs, and op points for both engines, generated from `data/derived/`.

### 4.3 Thermal and clock control

The Pi has a fan on the PWM header (`pwm-fan`, states 0–4, trips at 50 / 60 / 67.5 / 75 °C). `config.txt` had the study's `temp_limit=70`. *(2026-12-20, user OK: back to the Pi 5 default `temp_limit=85`, because at 70 the firmware soft limit tripped at ~66–68 °C even with the fan at full and invalidated 36 of 56 M1 pilot runs; `docs/METHOD.md` §2.)*

- **Bench mode** (runtime only, reverts on reboot, needs sudo with the user's OK): governor `performance` on all 4 CPUs, fan `cur_state=4`. Undone at the end of each block.
- **Logger at 1 Hz** for the whole run: `thermal_zone0` temperature, `vcgencmd get_throttled`, `vcgencmd measure_clock arm`, fan rpm, voltage alarm. `vcgencmd` needs the login user in the `video` group, a one-time sudo with the user's OK. Until then the logger falls back to sysfs temperature + `scaling_cur_freq` + the clock canary, and runs are marked "throttle-unverified".
- **A run is INVALID and is re-queued** if any of these hold:
  1. `get_throttled` bits 0–3 are set at any sample;
  2. sticky bits 16–19 became newly set during the run;
  3. the temperature reached ≥ 75 °C *(68 °C until 2026-12-20, when `temp_limit` went back to 85; `docs/METHOD.md` §2)*;
  4. the start temperature was > 55 °C (the runner waits for ≤ 55 °C before starting, with a 10-minute cap);
  5. the clock canary (a fixed dependent-add loop timed before and after each run) shows < 2.35 GHz effective;
  6. loadavg > 0.5 or an unexpected process > 5 % CPU at the start. *(M1: busy CPUs over a 2 s `/proc/stat` window > 0.5 instead of loadavg, which includes our own previous run; loadavg is recorded. Also added: any 1 Hz `measure_clock arm` sample < 2.35 GHz. Exact rules: `docs/METHOD.md` §2.)*
- **Environment:** room AC/fan setting noted in the manifest and kept constant (a lesson from an earlier project); no ssh traffic during runs (the runner is Pi-side and detached).

### 4.4 Repeatability rules

1. **The lock.** Every timed run and every build that uses more than one core for more than a minute holds `~/pi-lock` (protocol in §7.3). Nothing pi-infer runs is timed without it.
2. **A frozen campaign spec.** `campaigns/<name>.toml` lists engines, builds, models (sha256), tests, thread counts, CPU sets, N and order seed. It is committed **before** the campaign runs; the runner refuses to start on a dirty spec. The analysis rule (§4.6) is in `docs/METHOD.md`, also committed before the campaign.
3. **Warm-up.** One discarded warm-up run per (engine, model, threads) block. *(M1: interleaving leaves no blocks, so it is one discarded run per session plus llama-bench's own warm-up; `docs/METHOD.md` §1.)* The page cache is warm; the model's sha256 is verified at campaign start (another project power-cuts the Pi, so files can rot).
4. **N = 10 valid runs per cell.** Engines are **interleaved in randomised blocks** (seeded), not "all A then all B", so drift hits both engines equally.
5. **Same day, same boot.** Ceilings (`membw`, `peakops`) are re-measured at the start and end of each campaign. A > 3 % change between start and end flags the campaign. *(baseline-v1: flagged and accepted as noise, `docs/METHOD.md` §4.)*
6. **Statistics.** Median + IQR per cell. The engine ratio is reported as the **ratio of medians with a bootstrap 95 % CI** (10,000 resamples, percentile method).
7. **Claim words.**
   - "Faster" or "slower" is used only when the CI excludes 1.0 and the difference is ≥ 3 %.
   - "Parity" is used when the CI lies within [0.97, 1.03].
   - Otherwise the result is "no detectable difference".
8. **Environment recorded per run:**
   - kernel (`uname -r -v`, not `/proc/version`, which names the build host)
   - cmdline and a hash of config.txt
   - bootloader version
   - governor and fan state
   - binary sha256, git commit and rustc version
   - llama.cpp tag and build flags
   - OpenMP environment variables
   - temperatures before and after, and the room note

### 4.5 Where raw data lives

| What | Where | In git? |
|---|---|---|
| Per-run records | Pi: `~/pi-infer/runs/<campaign>/<run_id>.jsonl` + `manifest.json` (spec hash, environment snapshot, validity verdict, thermal CSV) → pulled to `data/raw/<campaign>/` | Yes; small (JSONL/CSV, a few MB per campaign) |
| Big artefacts | Golden `.npy` files, KLD base files (~3 GB), full PPL logs | **No.** Kept locally plus GitHub release assets (or Zenodo) with sha256 listed in `data/ARTIFACTS.toml`. Large files would stay in the git history for good. |
| Derived | `data/derived/*.csv`, made by `harness/analysis/derive.py` from raw only | Yes |
| Tables and figures | README table, `docs/ROOFLINE.md` figures, made by `harness/report.py` | Yes; generated, **never hand-typed** |

### 4.6 How each claim is checked

| Claim type | Evidence | Check |
|---|---|---|
| "pinfer X tok/s, a× llama.cpp" | Campaign raw → derived | `claims.toml` lists each README number with its query and tolerance. The CI job `claims` recomputes them and fails on mismatch. |
| "Matches HF fp32" | Golden files (provenance: transformers/torch versions, model revision) | NMSE < 1e-6 on final logits at every position, identical top-1 everywhere, identical 128-token greedy continuation. Per-layer NMSE table in the report. (Thresholds follow llama.cpp's [check-nmse.py](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/examples/model-conversion/scripts/utils/check-nmse.py) scale: < 1e-6 identical, < 1e-4 excellent.) |
| "Same accuracy as llama.cpp" | `llama-perplexity --kl-divergence-base` from the F16 model; pinfer reads the **same base file** (format documented in [perplexity.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/perplexity/perplexity.cpp)) | KLD(engine vs F16) for both engines: pinfer ≤ 1.05× llama.cpp's. KLD(pinfer vs llama.cpp) ≤ max(0.1 × quant KLD, 1e-4), and same-top-p ≥ 99 %. **The thresholds are set from the first M4 measurement, then frozen in METHOD.md before W12.** |
| "PPL equal" | Wikitext-2 test, ctx 512, second half of each window scored, the llama.cpp chunking ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)) | Paired bootstrap over chunks of the PPL ratio pinfer / llama.cpp; equivalent if the whole 95 % CI lies within 0.995–1.005 (`docs/METHOD.md` §6.4). |
| "F % of the ceiling" | Ceilings measured the same day + bytes/token model + PMU bytes | Ceiling and achieved numbers come from the same campaign. The PMU bytes must agree with the model within 10 %, or the gap is explained in the report. |
| "Fusion cut decode by H %" | A/B builds (feature flag) in one interleaved mini-campaign | Same rules: N = 10, ratio CI. |

**Change 2026-12-20 (M4; approved by the user on 2026-12-20): the "Same accuracy as llama.cpp" bars.**
- **Old bars.** KLD(pinfer vs llama.cpp) ≤ max(0.1 × quant KLD, 1e-4) and same-top-p ≥ 99 %.
- **Why they go.** No two correct implementations meet them. On 0.6B Q8_0 (9 × 512 wikitext chunks):
  - llama.cpp against itself, with only flash attention switched off: KLD 0.00140, same-top 97.56 %.
  - pinfer against itself, with only the KV cache type changed: 0.00156 / 97.30 %.
  - pinfer vs llama.cpp: 0.00147 / 97.30 %.
  - Cause: Q8_0 activation rounding turns any ulp-level difference into this floor. With f32 activations the same KV change gives < 5e-7 / 99.87 %.
- **New gates** (`docs/METHOD.md` §6, v2). The floor is llama.cpp FA-off vs FA-on, measured per model × quant type.
  - G1: KLD(pinfer vs F16) ≤ 1.05 × llama.cpp's (unchanged).
  - G2: KLD(pinfer vs llama.cpp) ≤ 1.5 × floor KLD.
  - G3: same-top-p ≥ floor same-top-p − 1 pp.
- **Unchanged.** The f32 golden test ("Matches HF fp32") stays the strict ulp-level check. It catches bugs the Q8_0 floor would hide.

**Change 2026-12-22 (M8; chosen by the user on 2026-12-22, before any full-file perplexity result existed): the "PPL equal" rule.**
- **Old rule.** Equal if the 95 % CI of the paired PPL difference contains 0.
- **Why it goes.** M4's 9 chunks predict a 95 % CI of about ±0.05 % (Q8_0) and ±0.08 % (Q4_0) PPL over the 584 chunks. At that precision the old rule fails one of the two tests about 10 % of the time even with equal engines, and it would fail harmless differences of 0.1 %.
- **New rule** (`docs/METHOD.md` §6.4, v3). Equivalence: the whole 95 % paired-bootstrap CI of the PPL ratio pinfer / llama.cpp lies within 0.995–1.005, for 1.7B Q8_0 and for 1.7B Q4_0. The point estimate alone isn't enough. Whether each CI contains 1 is reported whatever the verdict.
- **Frozen.** The rule doesn't change after this commit.

---

## 5. Test strategy and CI

### 5.1 Test layers

1. **Unit tests** (laptop and CI):
   - GGUF parser on hand-built files: truncated, misaligned, huge counts, wrong types;
   - block dequantisation bit-exact against the `gguf` Python package;
   - tokenizer: exact IDs vs HF `tokenizers` on wikitext-2 plus an edge corpus (CJK, emoji, whitespace runs, digits, special tokens, invalid UTF-8 bytes);
   - samplers vs a Python reference on fixed logits.
2. **Kernel property tests.** Every NEON kernel must equal the scalar reference on random shapes, including ragged edges and K not a multiple of the tile:
   - integer parts bit-exact;
   - float results within 1e-6 relative (accumulation order differs);
   - proptest with fixed seeds in CI.
3. **Golden model tests:**
   - CI: the tiny random Qwen3 and SmolLM2-135M vs HF fp32 (golden files generated once and cached by sha256);
   - laptop: Qwen3-0.6B / 1.7B full golden.
4. **End-to-end:** greedy 32/128-token continuations equal to golden; `pinfer eval` on a 4-chunk PPL subset equal to a stored value (catches silent regressions).
5. **Fuzzing:** `cargo fuzz` targets for the GGUF parser and tokenizer (nightly, run in WSL). A short run happens in CI weekly; long runs are local.
6. **Harness tests:** pytest for validity gates (synthetic thermal logs with injected throttle bits), bootstrap (known distributions), claims checker, campaign spec loader.
7. **ISA audit:** disassemble the release aarch64 binary (`llvm-objdump` from rustup `llvm-tools`) and fail if any instruction beyond the A76 appears (`smmla`, `bfdot`, `bfmmla`, SVE). This guards against a wrong `target-cpu` or a stray `-C target-feature`.

### 5.2 CI without the Pi (GitHub Actions)

| Job | Runner | What |
|---|---|---|
| `lint` | ubuntu-latest | `cargo fmt --check`, `clippy -D warnings` |
| `test-x86` | ubuntu-latest | Unit tests, scalar kernels, tiny-model golden, harness pytest |
| `test-a76-qemu` | ubuntu-latest | `cargo test --target aarch64-unknown-linux-musl` with `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="qemu-aarch64 -cpu cortex-a76"` ([cargo config](https://doc.rust-lang.org/cargo/reference/config.html), [QEMU](https://www.qemu.org/docs/master/system/arm/emulation.html)). The CPU model has exactly the A76 features, so a stray instruction raises SIGILL. Works for private repos too. |
| `test-arm-native` | ubuntu-24.04-arm (only once public: free with 4 vCPU; private repos pay since [2026-01-29](https://blog.github.com/changelog/2026-01-29-arm64-standard-runners-are-now-available-in-private-repositories/)) | Native NEON tests, faster than QEMU. The Neoverse N2 has i8mm, so `PINFER_ISA=dotprod` forces the A76 path. |
| `isa-audit` | ubuntu-latest | §5.1 (7) |
| `claims` | ubuntu-latest | Recompute every README number from `data/derived` (§4.6) |
| `fuzz-weekly` | ubuntu-latest, scheduled | 10 minutes per target |

The CI cache holds SmolLM2-135M Q8_0 and tokenizer files, keyed by sha256. The private-repo minute budget is kept small: QEMU tests run only tiny models and a few tokens.

### 5.3 Hardware tests (self-hosted, optional, in buffer weeks)

- `pi-smoke.yml`, `workflow_dispatch` only. **Never** on `pull_request`, because the repo will be public.
- It runs on a **laptop-hosted self-hosted runner**. It gets its own registration and folder.
- Steps:
  1. ssh to the Pi over the wire;
  2. take `~/pi-lock` and exit if it is held;
  3. upload the binary;
  4. greedy 32-token Qwen3-0.6B Q4_0 must equal golden;
  5. tg32 × 3 must be within 10 % of the last campaign median;
  6. release the lock.
- If the Pi is unreachable or locked, the job fails soft ("skipped: Pi busy").

---

## 6. Schedule

**Rules.** 7 h/week. W*n* starts on 2026-12-18 + 7(*n*−1), a Friday. "Pi h" is exclusive Pi time under the lock, mostly unattended. Each milestone has a **done test** that can be checked.

### 6.1 MVP (W1–W13, 89 h) + buffer (W14–W15, 14 h)

| Week (start) | Milestone | Work | Done test | h | Pi h |
|---|---|---|---|---|---|
| **W1** (Fri 12-18) | **M0 Setup** | `git init`; Cargo workspace skeleton; `rust-toolchain.toml` pinned to 1.99; `.cargo/config.toml` (musl + rust-lld); MIT LICENSE; `.gitattributes` eol=lf; CI `lint` + `test-x86` + `test-a76-qemu` on a hello-kernel test. `harness/` uv project (Python 3.12, torch CPU, transformers, numpy, gguf) with pinned versions. **Collect user OKs** (video group, bench mode). Pi: `~/pi-infer/`, lock tool, `env-snapshot`; llama.cpp b13385 tarball scp'd and both builds compiled under the lock. Laptop (WSL): x86 llama.cpp b13385 for convert/quantise; Qwen3-0.6B + 1.7B converted (F16/BF16/F32 for 0.6B, Q8_0, Q4_0); `MODELS.toml` with sha256; copied to the Pi. | CI green on all three jobs. On the Pi, `sha256sum -c` passes and `llama-cli -m qwen3-0.6b-q4_0.gguf -n 16` prints text. `pi-lock` refuses when the lock is held (tested with a dummy holder). | 7 | 2 |
| **W2** (12-25) | **M1 Ceilings + baseline** | `tools/membw` (read/copy/triad, T=1..4, size sweep), `tools/peakops` (SDOT vec/lane, FMLA f32/f16). `pinfer-lab`: thermal logger, validity gates, `pinfer-measure` (RSS + PMU), Pi-side campaign runner reading a TOML spec. PMU bytes calibrated against membw. **Baseline campaign:** llama.cpp (both builds) × Qwen3-0.6B/1.7B × Q8_0/Q4_0 × T=1..4 × pp512/tg128, N=10. | membw 1T read within ±15 % of the published 13.8 GB/s. peakops SDOT ≥ 95 % of 153.6 GOP/s per core. Baseline table generated by script from raw data. Qwen3-0.6B Q4_0 tg within ±25 % of published ~25 tok/s (sanity only; on 2026-12-21 the anchor was corrected to ~32 tok/s from the DRAM bound, `docs/METHOD.md` §5). | 7 | 5 |
| **W3** (01-01) | **M2 GGUF + tokenizer** | GGUF v3 parser (mmap, bounds-checked), `pinfer inspect` (diffed against `gguf-dump`), F32/F16/BF16/Q8_0/Q4_0 dequant, fuzz targets. BPE tokenizer with the Qwen2 pre-tokeniser and special tokens. | Dequant bit-exact vs the `gguf` package on every tensor of Qwen3-0.6B Q8_0/Q4_0. Token IDs identical to HF `tokenizers` on the full wikitext-2 test set + edge corpus. The fuzzer runs 10 minutes clean. | 7 | 0 |
| **W4–W5** (01-08 – 01-21) | **M3 f32 reference forward + golden harness** | Arch config from GGUF metadata (qwen3, llama); scalar f32 forward (RMSNorm, NeoX RoPE, QK-norm, GQA attention, SwiGLU, tied head); f32 KV cache. `harness/reference.py` writes HF fp32 golden logits + per-layer hidden states with provenance. `pinfer dump` and `compare.py`. | Qwen3-0.6B f32 GGUF vs HF fp32: NMSE < 1e-6 at all positions on 8 prompts, identical top-1, identical 128-token greedy continuation. Same for 1.7B (laptop) on 4 shorter prompts. Tiny Qwen3 + SmolLM2-135M golden tests in CI. | 13 | 0.5/wk |
| **W6** (01-22) | **M4 Sampling, CLI, scalar quant path** | Samplers; `pinfer run/bench/eval/dump/inspect`; scalar Q8_0/Q4_0 matvec with Q8_0 activation quantisation; f16 KV cache. `pinfer bench` follows the llama-bench definitions. First KLD vs llama.cpp on the same file, **thresholds then frozen**. | Sampler tests pass. The scalar quant path vs llama.cpp on the same Q8_0 file has same-top-p ≥ 99 % over 2k wikitext tokens. KLD gates written into METHOD.md. | 7 | 1 |
| **W7** (01-29) | **M5 NEON Q8_0 GEMV + thread pool** | Load-time repack (4-row interleave, aligned anon memory, mapping dropped); NEON activation quantise; NEON Q8_0 GEMV; `pinfer-pool` (pinned workers, spin-then-futex barrier); decode end-to-end on the Pi. glibc-vs-musl check. | NEON == scalar (proptest) in QEMU CI and on the Pi. Qwen3-1.7B Q8_0 tg128 ≥ 0.7× llama.cpp at the best T (interim). Kernel GB/s reported as % of membw. | 7 | 2 |
| **W8** (02-05) | **M6 Q4_0 + fusion + profiler** | NEON Q4_0 GEMV (nibble unpack, offset fold); fusions (§3.5), each A/B-measured; `prof` per-op timers; first decode roofline. | Q4_0 decode ≥ 0.8× llama.cpp (the MVP floor) at the best T. The profiler accounts for ≥ 95 % of token time. Each fusion has an A/B with CI. | 7 | 2 |
| **W9–W10** (02-12 – 02-25) | **M7 Prefill GEMM + batched attention** | Activation packing; SDOT by-element micro-kernel; L1/L2 blocking; 2-D tile partition; tiled causal attention; separate thread counts per phase; tile-size sweep. | pp512 ≥ 0.6× llama.cpp at T=4 for Q8_0 and Q4_0 (floor). GEMM GOP/s and % of SDOT peak reported per shape. NEON GEMM == scalar on random ragged shapes. | 13 | 2/wk |
| **W11** (02-26) | **M8 Quality campaign** | `pinfer eval ppl` with llama.cpp chunking; KLD base reader. F16 base for 1.7B made on the laptop (x86 llama.cpp, 40 chunks ≈ 3 GB) and copied over. Full wikitext-2 PPL for both engines × Q8_0/Q4_0 on the Pi in evening blocks. | D3 met: KLD and same-top-p gates pass, PPL equivalent within ±0.5 % by paired bootstrap (§4.6); quality table generated. | 7 | 5 |
| **W12** (03-05) | **M9 Results campaign v1** | Freeze the spec + METHOD.md, commit, then run: 3 engine builds (pinfer, llama.cpp default, llama.cpp pthread) × 0.6B/1.7B × Q8_0/Q4_0 × T=1..4 × {pp512, tg128, tg128@d2048} + memory + load time; ceilings at start and end. Roofline figure. `report.py` + `claims.toml`. | D4 + D5 + D6 met: ≤ 10 % invalid reruns, the README table is generated, the `claims` CI job is green. | 7 | 6 |
| **W13** (03-12) | **M10 Write-up + publish decision** | README with the results table; `docs/METHOD.md`, `ROOFLINE.md`, `RESULTS.md`; blog post #1 draft; the **public/private decision with the user**; `harness/repro.sh` for a mini campaign from a clean clone. | D7 met. A repro dry run from a clean clone on the Pi reproduces one headline cell within its CI. | 7 | 0.5 |
| **W14–W15** (03-19 – 04-01) | **Buffer** | Closing missed floors (§1), or slippage. If unused: the `pi-smoke` self-hosted job (§5.3), then start stretch early. | — | 14 | 0–4 |

**M4 done-test change, 2026-12-20 (approved by the user on 2026-12-20).**
- **Old.** "Same-top-p ≥ 99 % vs llama.cpp on the same Q8_0 file" is unreachable: llama.cpp against itself, with flash attention toggled, gives 97.56 %.
- **New.** The M4 done test is the G1–G3 gates of `docs/METHOD.md` §6 (see the change note under §4.6), on 0.6B and 1.7B × Q8_0 and Q4_0, 9 chunks each.

**MVP cut line: end of W13, Thu 2027-03-18 (89 h). With the buffer: Thu 2027-04-01 (103 h).**
The buffer also absorbs lost weeks. The holidays fall in W2 (Christmas) and W3 (New Year). Up to two lost weeks keep the 04-01 end date; beyond that the stretch shrinks, not the MVP.

### 6.2 Stretch (W16–W25, 70 h). The go/no-go and order are the user's call at W15.

| Weeks | Item | Done test | h | Pi h/wk |
|---|---|---|---|---|
| W16–W17 (04-02 – 04-15) | **S1 K-quants:** NEON dotprod Q4_K + Q6_K GEMV/GEMM, default-mix Q4_K_M files. Compared with llama.cpp's 8x4 dotprod kernels ([PR #17494](https://github.com/ggml-org/llama.cpp/pull/17494)). | Q4_K_M runs, KLD gates pass, campaign cells added with CIs | 14 | 3 |
| W18 (04-16) | **S2 Long context:** tg at depths 0/1k/4k/8k; q8_0 KV option; attention's share of the roofline (KV bytes/token) | tg-vs-depth curves for both engines; the KV-bytes model agrees with PMU within 10 % | 7 | 4 |
| W19 (04-23) | **S3 System ablation:** rt-v2 vs preempt-v2 vs stock Ubuntu 6.8 (4K pages) vs `numa=fake=8`; reboots under the lock with the user's OK | Table of pp/tg per system with CIs; page-size and NUMA effects stated with mechanism | 7 | 8 |
| W20–W21 (04-30 – 05-13) | **S4 Second architecture or a bigger model:** Qwen3.5-0.8B/2B (Gated DeltaNet + short conv kernels) **or** Qwen3-4B Q4_0 | Golden vs HF passes; benchmark cells added | 14 | 3 |
| W22–W24 (05-14 – 06-03) | **S5 CUDA backend** (RTX 3070 Ti Laptop): `pinfer-cuda` via cudarc + NVRTC; Q4_0/Q8_0 dp4a GEMV, decode roofline vs measured GPU bandwidth (448 GB/s theoretical); vs llama.cpp CUDA build at the same tag. **Check the GPU is idle (`nvidia-smi`) before every run**, because the user games on it. | Golden gates on GPU; decode at F % of measured bandwidth with CIs | 21 | 0 |
| W25 (06-04 – 06-10) | **S6 Upstream PR + write-up #2** | PR opened (§8.4); blog post #2 | 7 | 0.5 |

**Full run: 25 weeks, ~175 h, ends Thu 2027-06-10.**

**Optional, not scheduled** (each could replace S4 or S5):
- dotprod Q3_K/IQ4_XS kernels for llama.cpp (the strongest upstream candidate);
- LUT (TBL) vs SDOT for 2–3-bit weights;
- speculative decoding (0.6B drafting for 1.7B/4B);
- nightly perf-regression CI on the self-hosted runner.

Energy per token is out of scope: it needs a USB power meter, and the project is zero-cost.

### 6.3 First week (W1, Fri 12-18 → Thu 12-24): concrete tasks

1. ~~Get the user's answers to the open questions.~~ Done 2026-12-19 (§9.2).
2. Laptop:
   - `git init -b main` (already done during planning);
   - workspace skeleton, toolchain pin, `.cargo/config.toml`, LICENSE, CI with three jobs on a trivial kernel test;
   - `harness/` uv project with pinned torch-cpu/transformers/gguf.
3. WSL: fetch the llama.cpp b13385 tarball and build the x86 convert/quantise tools; download Qwen3-0.6B/1.7B at pinned revisions; convert and quantise; write `MODELS.toml` with sha256.
4. Pi (≈ 2 h, under the lock):
   - `mkdir ~/pi-infer`;
   - scp the tarball and models;
   - build llama.cpp default + pthread (≈ 30–40 minutes unattended);
   - `sha256sum -c`;
   - llama-cli smoke test;
   - run the `env-snapshot` script once;
   - one sudo session, approved by the user on 2026-12-19:
     - `usermod -aG video <user>`;
     - install the `pinfer-benchmode` helper and its sudoers drop-in (§7.1), checked with `visudo -cf`;
     - test `on`, `status`, `off`;
     - log every change in the Pi's change log.

---

## 7. Hardware and Pi time

### 7.1 Setup

| Machine | State (probed 2026-12-17, read-only) | pi-infer needs |
|---|---|---|
| **Pi 5** (`rt-testbed`) | 8 GB, no swap; Ubuntu 24.04.4; booted `6.12.105-rt-v2+` (PREEMPT_RT); installed `{rt-v1,rt-v2,preempt-v2,voluntary-v2}` and Ubuntu 6.8 raspi (held); gcc 13.3, cmake, make, git, python3.12 + numpy (no clang/rust/perf); PMU exposed, `perf_event_paranoid=2`; fan states 0–4; `temp_limit=70`; NVMe: 89 GB free on `/`; Ethernet only (no internet) | Nothing installed system-wide. Everything under `~/pi-infer/`. Static binaries by scp. llama.cpp built in place. |
| **Laptop** | Rust 1.99 stable + nightly-2026-10-31, `aarch64-unknown-linux-musl` target; WSL Ubuntu 24.04 (gcc 13.3, `aarch64-linux-gnu-gcc`); uv, cmake, ninja; RTX 3070 Ti Laptop 8 GB, CUDA 13.1; 176 GB free | uv env (~2 GB with torch-cpu); HF downloads ~10 GB (0.6B + 1.7B safetensors, later 4B); f32 golden for 1.7B needs ~8 GB RAM, so **stop WSL** while it runs; x86 llama.cpp in WSL |
| **Network** | Pi and laptop connected by an Ethernet cable, access by ssh | Campaigns run **Pi-side** (detached `systemd-run --user` or `nohup`), so the laptop can sleep or move; results are pulled afterwards |

**sudo on the Pi (each needs the user's OK and is logged on the Pi):**

| Action | When | How to undo |
|---|---|---|
| `usermod -aG video <user>` | Once | `gpasswd -d <user> video` |
| Bench mode: governor `performance` + fan `cur_state=4` | Per block | Reverted at the end of the block; a reboot also reverts it |
| **Chosen (2026-12-19):** a root-owned `/usr/local/sbin/pinfer-benchmode {on\|off\|status}` helper and the sudoers drop-in `/etc/sudoers.d/pinfer-benchmode` (`<user> ALL=(root) NOPASSWD: /usr/local/sbin/pinfer-benchmode on, … off, … status`, checked with `visudo -cf`) | Installed once in W1 (done; source in `pi/`) | `rm` both files |

What the helper does (as installed in W1; source `pi/pinfer-benchmode`):
- `on` saves the governor, the four active trip temperatures and the fan state to `/run/pinfer-benchmode.state`. It then sets the `performance` governor on CPUs 0–3 and drives the fan to `cur_state=4`.
- `off` restores the saved state and deletes the file.
- `status` prints the governor, thermal policy, temperature, active trips and fan state/rpm.
- It accepts no other arguments and no paths, reads no environment, and logs through `logger -t pinfer-benchmode`.
- **Fan control, measured in W1:**
  - `step_wise` overrides a manual fan state: a written `cur_state=4` was back at 2 within 10 s.
  - `user_space` is not compiled into this kernel; `step_wise` is the only policy.
  - So instead, `on` lowers the four *active* trips of `thermal_zone0` to 20.0/20.5/21.0/21.5 °C, and `step_wise` itself holds the fan at state 4. In the test it held for 60 s at 8,650 rpm.
  - The 110 °C critical trip is never touched.
  - `off` restored the trips to 50/60/67.5/75 °C.

A reboot clears the state either way. Siblings may reuse the same pattern.

Kernel reboots are only for campaign weeks and only if the shared lab kernel doesn't qualify (§3.8).

### 7.2 Exclusive Pi hours per week

| Week | W1 | W2 | W3 | W4–5 | W6 | W7–10 | W11 | W12 | W13 | W14–15 | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pi h/wk | 2 | 5 | 0 | 0.5 | 1 | 2 | 5 | 6 | 0.5 | 0–4 | 3 | 4 | 8 | 3 | 0 | 0.5 |

- **Typical: ~2 h/week; 5–6 h in the three campaign weeks (W2, W11, W12). MVP total ≈ 29 Pi-hours over 13 weeks.** Attended time is under 1 h/week; the rest is unattended blocks of ≤ 3 h.
- **Scheduling:** two other projects share the Pi. One needs overnight blocks from ~W8 on, so pi-infer takes **daytime/evening blocks**. The W12 campaigns split the week.

### 7.3 Lock protocol (shared)

- `~/pi-lock` holds one line: `project start-ISO8601 what`. It is created atomically with noclobber:
  `set -C; printf '%s %s %s\n' pi-infer "$(date -Is)" "<what>" > ~/pi-lock`
- If the lock exists, **refuse and print the holder**. Never break someone else's lock automatically. A trap removes our own lock on exit or error.
- pi-infer releases the lock with nothing of its own left running or unsynced (another project's power-cut tests may follow).
- **What needs the lock:** any timed run, llama.cpp builds, PPL/KLD runs, and the hardware CI job.
- **What doesn't:** scp of files, reading state, editing files under `~/pi-infer`.

### 7.4 NVMe disk space (budget ≤ 30 GB under `~/pi-infer`)

| Item | Size |
|---|---|
| Qwen3-0.6B: F32 2.4 + BF16 1.2 + Q8_0 0.64 + Q4_0 0.4 | ≈ 4.7 GB |
| Qwen3-1.7B: BF16 3.4 + F16 4.1 + Q8_0 2.2 + Q4_0 1.2 | ≈ 11 GB |
| KLD base (1.7B, 40 chunks) | ≈ 3 GB |
| llama.cpp sources + 2–3 builds | ≈ 1.5 GB |
| Runs, logs, binaries | < 1 GB |
| **MVP total** | **≈ 21 GB** |
| Stretch: Qwen3-4B Q4_0 2.4 + Qwen3.5 files ~3 + Q4_K_M files | +6 GB |

- The f32 1.7B file (6.8 GB) stays on the laptop.
- Writes are about 25 GB in total, written once. That is negligible wear.
- **Cleanup = `rm -rf ~/pi-infer`.**

### 7.5 Risks to the Pi and rollback

- **No EEPROM or bootloader change, no `apt` at all (no autoremove), no network-config change.** The only sudo actions are those listed in §7.1, and each is reversible.
- **Kernel switch** (only if §3.8 requires it): `tryboot` first (`reboot '0 tryboot'` with a pi-infer `tryboot.txt`), then `config.txt`, only with the user's OK. The research kernels are never deleted, and `config.txt.bak-<date>` is kept. Rollback = power cycle (tryboot) or restore the backup.
- **Losing access:** the wire is the only access. pi-infer never touches eth0. Last resort: the user power-cycles the Pi.
- **OOM:** no swap. Qwen3-4B Q8_0 (4.3 GB) + llama.cpp repack could exceed RAM, so 4B is Q4_0 only. The runner checks MemAvailable ≥ 2× model size before starting.
- **No numbers from other projects in the write-ups.** pi-infer publishes only its own new measurements.

---

## 8. Publication

### 8.1 Repo layout

```
pi-infer/
  Cargo.toml  rust-toolchain.toml  .cargo/config.toml  LICENSE (MIT)  README.md  PLAN.md
  crates/
    pinfer-gguf/  pinfer-tok/  pinfer-kernels/  pinfer-pool/  pinfer-model/
    pinfer-sample/  pinfer-cli/  pinfer-lab/  (pinfer-cuda/ in S5)
  tools/membw/  tools/peakops/
  fuzz/
  harness/            # uv project: reference.py compare.py models.py analysis/ report.py claims.py tests/
  campaigns/          # frozen TOML specs, one per campaign
  models/MODELS.toml  # pinned HF revisions, convert/quantise commands, sha256 (no weights in git)
  data/raw/<campaign>/  data/derived/  data/ARTIFACTS.toml
  docs/  METHOD.md  ROOFLINE.md  RESULTS.md  DESIGN.md  blog/
  .github/workflows/  ci.yml  pi-smoke.yml
```

### 8.2 README

- One paragraph on what it is.
- **A measured-results table** (generated): model, quant, phase, threads, pinfer tok/s, llama.cpp tok/s, ratio [95 % CI], % of ceiling, peak RSS.
- The roofline figure.
- The quality table (KLD, same-top-p, PPL).
- "How to reproduce" (`repro.sh`) and a hardware/environment block (board, cooling, kernel, llama.cpp tag, bootloader version).
- Links to METHOD.md and the raw data.
- Limitations stated plainly.

### 8.3 Write-ups

1. **#1 (W13): "A prefill and decode roofline for LLM inference on the Raspberry Pi 5, and what a from-scratch engine learns from it."** Method, ceilings, both engines, per-op profile, thread policy, identical-file accuracy. Hosted on GitHub Pages and linked from the README.
2. **#2 (W25):** the chosen stretch (K-quants, the system ablation, or CPU vs GPU roofline with S5).

Both use only pi-infer's own measurements.

### 8.4 Upstream contribution openings

| Target | Opening | Effort |
|---|---|---|
| **llama.cpp** | dotprod-only (non-i8mm) repack/GEMM for **Q3_K, Q2_K, IQ4_XS**, which are missing today on A76-class cores ([repack.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/repack.cpp)) | Medium–large: the optional item or S6 |
| **llama.cpp** | Evidence-backed docs or default change: decode threads vs prefill threads on bandwidth-limited SoCs (`-t` vs `-tb`); OpenMP pinning note for `--cpu-mask` | Small |
| **llama.cpp** | Any accuracy discrepancy found by the identical-file KLD comparison (bug report with repro) | Small |
| **Arm Learning Paths** ([repo](https://github.com/ArmDeveloperEcosystem/arm-learning-paths)) | A prefill/compute-roofline companion to the decode-roofline path | Medium |
| **candle** | Pi 5 / dotprod-only numbers and tests for the aarch64 repack ([PR #3697](https://github.com/huggingface/candle/pull/3697)) | Small |

**Publishing rules:**
- **Public only with the user's OK** (default: private until W13). Then public under Akkshar, MIT licence.
- Commits and pushes only when the user asks.

---

## 9. Risk register and open questions

### 9.1 Risks

| # | Risk | L | I | Mitigation / trigger |
|---|---|---|---|---|
| R1 | Prefill GEMM stays < 0.6× llama.cpp | M | H | Study the llama.cpp 4x4 and KleidiAI qsi4c32p layouts (reading is allowed; copying is not); sweep tile sizes; the profiler shows where time goes. If still < 0.6× at W10, publish the gap with its per-op explanation and use the buffer. |
| R2 | Decode can't beat llama.cpp (already 84–86 % of the ceiling) | H | L | Parity is the target. The differentiation is the roofline, thread policy and verified accuracy, not "faster". |
| R3 | Thermal throttling makes runs invalid (sustained 4T prefill with `temp_limit=70`) | M | M | Fan at 4, cool-down to ≤ 55 °C, short runs, room AC noted. If > 10 % of runs are invalid, ask the user (cooling change or `temp_limit`; no purchases). |
| R4 | Pi contention with other projects | H | M | Lock + calendar (§7.2); Pi-side runner for unattended daytime blocks; pi-infer avoids nights from W8. |
| R5 | Environment drift mid-project (a sibling switches kernel, an EEPROM update changes SDRAM tuning/NUMA) | M | H | Manifest records kernel, cmdline, config hash and bootloader version. Engines are compared **within one campaign only**. Ceilings are re-measured per campaign. Cross-campaign comparisons only when the environment matches. |
| R6 | Model files corrupted by another project's power-cut tests | M | M | sha256 at every campaign start; re-copy from the laptop. |
| R7 | Tokenizer edge cases (regex look-ahead, byte fallback) | M | M | `fancy-regex` or a hand-written splitter; full wikitext + edge-corpus equality test in M2. |
| R8 | Arch detail mismatches (RoPE layout, QK-norm order, tied head) | M | M | Per-layer golden NMSE locates the first wrong layer. |
| R9 | Laptop RAM for the 1.7B fp32 golden (~7 GB + activations) | M | L | Stop WSL; short prompts; fall back to 0.6B for full-length golden. |
| R10 | Schedule slip (20+ h/week across three projects; holidays in W2–W3) | H | M | Two buffer weeks; the MVP cut line is fixed; stretch go/no-go at W15. |
| R11 | Rust intrinsics codegen spills in the micro-kernel | L | M | `cargo asm` review in M7; inline `asm!` for that kernel only. |
| R12 | "Unfair baseline" criticism | M | M | Two (or three, with KleidiAI) llama.cpp builds; best T per phase for both; exact commands and raw data published; invite reproduction. |
| R13 | Licence slips (committing weights or WikiText) | L | M | `.gitignore` for `*.gguf` and `*.safetensors`, plus a CI check that fails on any file > 5 MB. |
| R14 | OOM (no swap) | L | M | Q4_0 only for 4B; MemAvailable check in the runner. |
| R15 | Private-repo CI minutes (arm64 billed since 2026-01) | M | L | QEMU on x86 runners while private; native arm64 job only once public. |

### 9.2 Decisions (the user, 2026-12-19)

The user chose the passwordless helper and took the defaults for everything else.

1. **Public or private:** **private until W13**, then public under Akkshar if the user says yes then.
2. **Primary model:** **Qwen3-1.7B**, with Qwen3-0.6B for development.
3. **Benchmark kernel:**
   - Use the shared lab kernel if it keeps PREEMPT (non-RT) and 16K pages; otherwise use `preempt-v2`.
   - A reboot under the lock in campaign weeks (W2, W11, W12) is OK, done the §7.5 way (tryboot first, research kernels kept).
   - One non-RT kernel as the shared default for all three projects is fine for pi-infer.
4. **sudo:**
   - Add the login user to `video` once.
   - Install the **passwordless bench-mode helper** (§7.1), so unattended runs need no password.
   - The one-time sudo session that installs both happens in W1 and is logged on the Pi.
5. **Lost weeks:** any lost time comes out of the two buffer weeks (W14–W15), so the MVP's latest end stays 2027-04-01. If more than two weeks are lost, the stretch shrinks; the MVP does not.
6. **Stretch priority:** the order in §6.2 (S1 → S6) stands until the go/no-go at W15.
7. **Pi time split:**
   - From W8 on, pi-infer runs in daytime and evening blocks; nights go to another project.
   - In W12, pi-infer runs Fri–Sun.

**Decisions of 28 December 2026 (the user):**

- Fused multiply-add stays in the engine from the version after M9's on, although gate G1 failed for 1.7B Q8_0 on one token (1.178, limit 1.05); both full-text checks passed. The failed gate is always reported with it ([fast-math.md](docs/fast-math.md)). The vector exponential was dropped.
- Merged into `main` the same day (190508b): `m9-campaign`, `m8-quality`, `gemm-test-gaps`, `fast-math-fused`. The published speeds were still those then of 891e21e, without fused multiply-add.
- The write-up says that AI sessions wrote the code.

**Decisions of 30 and 31 December 2026 (the user):**

- Campaign v4g measured the generation speed of the engine on `main` (190508b), with up to five tries per run after the long prompt. Its day 2 followed day 1 directly, without the 12 hours planned between them ([METHOD.md](docs/METHOD.md) §13).
- It is valid, so the README's table now shows 190508b. The article keeps the numbers of 891e21e and says so.

### 9.3 Still open

- ~~When the shared lab kernel lands and whether it qualifies (§3.8).~~ **Answered in W2:** K-lab `6.12.105-lab+` (PREEMPT, 16K pages, HZ 250, PMU exposed) qualifies. baseline-v1 ran on it, and it is frozen through M9 (§3.8).
- ~~Whether a manually set fan state stays put under the thermal governor (§7.1).~~ **Answered in W1:** no. `step_wise` reverts a manual state within 10 s, and there is no `user_space` policy. The helper lowers the active trips instead (§7.1).

---

## Appendix: facts this plan rests on (probed 2026-12-17, read-only)

**Pi:**
- **CPU:** 4× Cortex-A76 r4p1. Features as in §3.2 (no i8mm/bf16/sve). 1.5–2.4 GHz in 100 MHz steps; governor `ondemand`; `performance` available.
- **Memory:** 8051 MB, no swap. 1 NUMA node; the kernel has NUMA_EMU, but the cmdline has no `numa=fake`.
- **Firmware and boot config:** firmware adds `numa_policy=interleave`. Bootloader 2024-09-23. `tryboot.txt` exists (currently e2).
- **Kernel:** 16K pages, no THP or hugetlbfs, HZ 250.
- **Disk:** `/` 117 GB with 89 GB free (NVMe), `/boot/firmware` 276 MB free.
- **Thermal:** idle 44.1 °C with the fan at 0 rpm. `vcgencmd` is blocked (`/dev/vcio` is root:video 0660 and the login user is not in `video`).
- **Locking:** no `~/pi-lock` yet.

**Laptop:**
- Rust 1.99 stable; the probes confirmed the intrinsics listed in §3.1.
- RTX 3070 Ti Laptop at 0 % utilisation, driver 621.47, CUDA 13.1.

**Published reference numbers:** in §2, with sources.
