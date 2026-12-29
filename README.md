# pi-infer

An engine that runs language models on the Raspberry Pi 5's processor (4× Cortex-A76), written from scratch in Rust. It has its own GGUF loader, tokenizer, KV cache, sampling and matrix code for 8-bit and 4-bit weights, using the processor's vector instructions (NEON, SDOT). AI sessions (Claude) wrote the code under my direction.

It is measured against llama.cpp on the same board, with the same model files and the same Linux kernel. The article [How close can a Raspberry Pi 5 get to its limits when it runs a language model?](docs/writeup-1.md) explains what I found. The benchmark covers:
- prompt and generation speed
- memory use
- accuracy against Hugging Face transformers and llama.cpp
- how close each speed comes to the board's measured limits for memory and arithmetic (a roofline)

**Status:** the engine runs Qwen3 GGUF files in Q8_0 and Q4_0 form, and the results campaign is complete. [PLAN.md](PLAN.md) is the original plan with its goals and risks.

## Build and run

Rust installs the pinned toolchain by itself. This builds a static program for the Pi, on the Pi or on a PC:

```sh
cargo build --release --target aarch64-unknown-linux-musl -p pinfer-cli
```

The model files aren't in this repository. [models/make_models.sh](models/make_models.sh) downloads the original models and converts them on a Linux PC. Then, on the Pi:

```sh
./pinfer run qwen3-1.7b-q4_0.gguf --chat -p "Why is the sky blue?" -n 128
```

[harness/repro.sh](harness/repro.sh) repeats one of the ratios below on your own Pi 5. Use it at commit `6f5b9be`, which holds the engine measured here.

## Results

Prefill is reading the prompt, and decode is generating text. The tests are called `pp512` and `tg128`; the number is how many tokens are read or generated. Q8_0 and Q4_0 are 8-bit and 4-bit weights, and T is the number of threads. A ratio above one means that pinfer is ahead.

### Speed

Prefill of the 1.7B model, each engine at its best thread count, runs at 1.47× llama.cpp for Q8_0 and 0.90× for Q4_0. The Q8_0 ratio is 2.14× at four threads, but much of that is llama.cpp slowing down there; its best is at three threads. With one to three threads each, pinfer is ahead, at 1.09× to 1.15×.

**Much of the Q8_0 lead comes from one constant in llama.cpp.** It cuts each matrix into four pieces per thread, and with this model those are too large for the Pi's caches once four threads run. In an exploratory test with 16 pieces, llama.cpp's best rose from 59.5 to 79.1 tok/s. Against that, the lead would be roughly 1.09× instead of 1.47×, or about 1.19× instead of 1.57× for the newer engine on `main`. Both are rough, because the speeds come from different sessions ([llama-four-threads.md](docs/llama-four-threads.md)). All other figures here are for llama.cpp as it ships.

With each engine at its best thread count, the other results are:

- Prefill of the 0.6B model: 1.00× in Q8_0 and 0.86× in Q4_0.
- Decode in Q4_0: 0.96× for the 0.6B model and 0.90× for the 1.7B model.
- Decode in Q8_0: 1.05× for the 0.6B model. It is 1.03× for the 1.7B model, just over the three percent that [METHOD.md](docs/METHOD.md) requires for a gain. An extra test repeated that with five runs and one llama.cpp build and gave 1.00×, so treat the two as level there. pinfer's best Q8_0 decode is at one thread; with two or more threads each, llama.cpp's median is higher.

### After a long prompt

Here the engine first reads a long prompt (`tg128@d2048`, with the prompt's length in tokens after the d). The size of the lead depends on one llama.cpp setting, flash attention.

- **With it off**, which is llama.cpp's better setting there, pinfer decodes faster than llama.cpp: 1.20× in Q8_0 and 1.26× in Q4_0 for the 0.6B model, 1.03× and 1.07× for the 1.7B model (the extra test in [RESULTS.md](docs/RESULTS.md), on three threads).
- **Against llama.cpp's default**, which the table shows, it is 2.20× in Q8_0 and 2.64× in Q4_0 for the 0.6B model, 1.53× and 1.84× for the 1.7B model.

Four threads were left out for both engines, which favours pinfer (the note above the table says why).

Without a long prompt the default is llama.cpp's better setting: with flash attention off it runs at 0.46× to 0.70× its default speed in `pp512` and at 0.82× to 0.96× in `tg128`, measured with one build and two thread counts per test. So every other row compares with the default.

### Memory and accuracy

Without a long prompt, pinfer's peak memory is higher in all four models, at 1.06× to 1.09× llama.cpp's. After the long prompt it is between 0.75× and 1.02×.

On the 1.7B model and the whole wikitext-2 test set, the perplexity of both formats stays within half a percent of llama.cpp's, by a rule fixed before the test ([METHOD.md](docs/METHOD.md)).

The speeds in the table below belong to engine commit 891e21e (this and other ids in the results are from before the history was rewritten for publishing; [docs/COMMIT-IDS.md](docs/COMMIT-IDS.md) lists the ids here). Since then the engine uses fused multiply-add, which changes the last digits of its output. I measured its prompt speed in a second, smaller campaign: see the last paragraph under the table. Its generation speed wasn't measured again. It passes the same perplexity test, but failed one smaller check because of a single token: [docs/fast-math.md](docs/fast-math.md).

The table is generated from raw data by `harness/report.py`, and the `claims` CI job recomputes the table and every ratio in this section.

<!-- results:begin (harness/report.py; do not edit) -->

Results campaign v3 of pinfer's engine commit 891e21e: `results-v3a` (complete), `results-v3b` (complete), `results-v3d-d2048` (complete), `results-v3c-d2048` (complete), N = 10 valid runs per cell, at most 0.0% of a block's attempts invalid. Not measured: tg128@d2048 at T=4. Four threads at depth 2048 were left out of this campaign for both engines, because pinfer broke the 75 °C gate there in the first pilot, while reading the prompt. That pilot ran only the 1.7B model, with an earlier pinfer build. llama.cpp's four-thread runs passed it and were faster than its three-thread runs for both formats (one run each), so the best thread count at depth 2048 is the best of 1 to 3, and that favours pinfer.

| Model | Quant | Test | pinfer tok/s (T) | llama.cpp tok/s (build, T) | Ratio, each at its best T [95 % CI] | Ratio at T=4 [95 % CI] | % of ceiling, pinfer / llama.cpp | Peak RSS MiB, pinfer / llama.cpp |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | Q8_0 | pp512 | 191.38 (4) | 192.02 (pthread, 4) | 0.997 [0.988, 1.007] | 0.997 [0.988, 1.007] | 27 % / 28 % | 1561 / 1438 |
| Qwen3-0.6B | Q8_0 | tg128 | 19.20 (1) | 18.30 (default, 1) | 1.049 [1.042, 1.052] | 0.916 [0.912, 0.923] | 89 % / 84 % | 1561 / 1438 |
| Qwen3-0.6B | Q8_0 | tg128@d2048 | 10.77 (3) | 4.89 (pthread, 3) | 2.203 [2.166, 2.233] | – | 74 % / 34 % | 1561 / 1773 |
| Qwen3-0.6B | Q4_0 | pp512 | 190.77 (4) | 221.37 (default, 4) | 0.862 [0.858, 0.867] | 0.862 [0.858, 0.867] | 27 % / 32 % | 844 / 796 |
| Qwen3-0.6B | Q4_0 | tg128 | 31.75 (2) | 33.18 (pthread, 2) | 0.957 [0.952, 0.960] | 0.811 [0.806, 0.815] | 83 % / 86 % | 844 / 796 |
| Qwen3-0.6B | Q4_0 | tg128@d2048 | 14.74 (3) | 5.57 (pthread, 3) | 2.644 [2.610, 2.660] | – | 67 % / 25 % | 908 / 1207 |
| Qwen3-1.7B | Q8_0 | pp512 | 85.99 (4) | 58.51 (pthread, 3) | 1.470 [1.466, 1.479] | 2.142 [2.130, 2.166] | 39 % / 36 % | 4155 / 3875 |
| Qwen3-1.7B | Q8_0 | tg128 | 6.99 (1) | 6.76 (pthread, 1) | 1.034 [1.016, 1.039] | 0.914 [0.911, 0.916] | 93 % / 90 % | 4155 / 3875 |
| Qwen3-1.7B | Q8_0 | tg128@d2048 | 4.99 (3) | 3.27 (pthread, 3) | 1.527 [1.524, 1.532] | – | 81 % / 53 % | 4155 / 4068 |
| Qwen3-1.7B | Q4_0 | pp512 | 84.52 (4) | 93.46 (default, 4) | 0.904 [0.897, 0.910] | 0.904 [0.897, 0.910] | 39 % / 43 % | 2218 / 2085 |
| Qwen3-1.7B | Q4_0 | tg128 | 11.32 (2) | 12.64 (pthread, 2) | 0.895 [0.888, 0.906] | 0.872 [0.868, 0.875] | 84 % / 94 % | 2218 / 2085 |
| Qwen3-1.7B | Q4_0 | tg128@d2048 | 7.80 (3) | 4.24 (pthread, 3) | 1.840 [1.834, 1.846] | – | 74 % / 40 % | 2218 / 2434 |

Medians. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`). The ceiling is measured memory read bandwidth for tg and the measured SDOT peak for pp, at the same thread count. tg128@d2048 generates after a 2048-token prompt; its share counts the KV cache that it reads as well. **tg128@d2048 compares with llama.cpp's default, flash attention on. With it off, llama.cpp is faster there, and pinfer's ratio is only 1.197 (Qwen3-0.6B Q8_0), 1.262 (Qwen3-0.6B Q4_0), 1.032 (Qwen3-1.7B Q8_0), 1.075 (Qwen3-1.7B Q4_0), at T=3.** In tg128, turning it off doesn't make llama.cpp faster. In pp512, turning it off doesn't make llama.cpp faster. Every cell: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).

**The engine on `main` is newer (190508b, with fused multiply-add).** Ratios of its pp512 speed, measured in two sessions, the second 13 h after the first. To the engine in the table: 1.109 (Qwen3-0.6B Q8_0), 1.118 (Qwen3-0.6B Q4_0), 1.076 (Qwen3-1.7B Q8_0), 1.074 (Qwen3-1.7B Q4_0). To llama.cpp: 1.113 (Qwen3-0.6B Q8_0), 0.962 (Qwen3-0.6B Q4_0), 1.573 (Qwen3-1.7B Q8_0), 0.969 (Qwen3-1.7B Q4_0). Generation was not measured again. Fused multiply-add changes the last digits of the output. It passed both full-text accuracy checks and failed one smaller check, because of a single token ([fast-math.md](docs/fast-math.md)).

<!-- results:end -->

## Licence

MIT, see [LICENSE](LICENSE). Parts that follow llama.cpp are credited in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). No model weights or datasets are stored in this repository. Scripts download them at pinned revisions under their own licences.
