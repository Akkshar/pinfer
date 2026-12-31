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

[harness/repro.sh](harness/repro.sh) repeats one of the ratios of the engine before this one on your own Pi 5. Use it at commit `6f5b9be`, which holds that engine. Its ratios are in [docs/RESULTS.md](docs/RESULTS.md).

## Results

Prefill is reading the prompt, and decode is generating text. The tests are called `pp512` and `tg128`; the number is how many tokens are read or generated. Q8_0 and Q4_0 are 8-bit and 4-bit weights, and T is the number of threads. A ratio above one means that pinfer is ahead.

### Speed

These are the speeds of the engine on `main`, commit 190508b (this and other ids in the results are from before the history was rewritten for publishing; [docs/COMMIT-IDS.md](docs/COMMIT-IDS.md) lists the ids here), each engine at its best thread count. Prefill of the 1.7B model runs at 1.57× llama.cpp for Q8_0 and 0.97× for Q4_0.

**Much of the Q8_0 lead comes from one constant in llama.cpp.** It cuts each matrix into four pieces per thread, and with this model those are too large for the Pi's caches once four threads run. In an exploratory test with 16 pieces, llama.cpp's best rose from 59.5 to 79.1 tok/s. Against that, the lead would be roughly 1.19× instead of 1.57×. That is a rough figure, because the speeds come from different sessions ([llama-four-threads.md](docs/llama-four-threads.md)). All other figures here are for llama.cpp as it ships.

The other results without a long prompt are:

- Prefill of the 0.6B model: 1.11× in Q8_0 and 0.96× in Q4_0.
- Decode in Q8_0: 1.06× for the 0.6B model. The 1.7B model is level, at 1.01×.
- Decode in Q4_0: 0.92× for the 1.7B model. The 0.6B model is level, at 0.98×.

Level means that the difference is under three percent, too small for a claim by [METHOD.md](docs/METHOD.md).

### After a long prompt

Here the engine first reads a long prompt (`tg128@d2048`, with the prompt's length in tokens after the d). The size of the lead depends on one llama.cpp setting, flash attention.

- **With it off**, which is llama.cpp's better setting there, pinfer decodes faster than llama.cpp: 1.23× in Q8_0 and 1.32× in Q4_0 for the 0.6B model, 1.04× and 1.10× for the 1.7B model. This smaller lead is the one that counts.
- **Against llama.cpp's default** it is 2.30× in Q8_0 and 2.81× in Q4_0 for the 0.6B model, 1.55× and 1.89× for the 1.7B model.

Both engines ran on three threads. Four were left out for both, which favours pinfer ([RESULTS.md](docs/RESULTS.md) says why).

Without a long prompt the default is llama.cpp's better setting: with flash attention off it runs at 0.46× to 0.70× its default speed in `pp512` and at 0.82× to 0.96× in `tg128`, measured with one build and two thread counts per test. So every other row compares with the default.

### Memory and accuracy

Without a long prompt, pinfer's peak memory is higher in all four models, at 1.06× to 1.09× llama.cpp's. After the long prompt it is between 0.75× and 1.02×.

On the 1.7B model and the whole wikitext-2 test set, the perplexity of both formats stays within half a percent of llama.cpp's, by a rule fixed before the test ([METHOD.md](docs/METHOD.md)).

The engine on `main` uses fused multiply-add, which changes the last digits of its output. It passes the same perplexity test, but failed one smaller check because of a single token: [docs/fast-math.md](docs/fast-math.md). Compared with the engine before it (891e21e), prefill gained 1.07× to 1.12×. Decode is unchanged without a long prompt and gained at most 1.05× after one.

The table is generated from raw data by `harness/report.py`, and the `claims` CI job recomputes the table and every ratio in this section.

<!-- results:begin (harness/report.py; do not edit) -->

The engine on `main`, commit 190508b, measured on two days with 5 valid runs per cell on each: prompts in campaign v4p (`results-v4p-day1` and `results-v4p-day2`), generation in campaign v4g (`results-v4g-day1-*` and `results-v4g-day2-*`). At most 3.6% of a part's attempts were invalid. In campaign v4g, a day here is a session, and day 2 began directly after day 1. So the two show less about how much a speed changes from one day to the next than campaign v4p's, which lay at least 12 h apart. The plan had asked for that here too; it was changed during day 1, before any speed had been read (METHOD.md §13). pp512 ran on 3 and 4 threads, tg128 on 1 and 2, and tg128@d2048 on 3: where campaign v3 had found every engine's best speed. The other thread counts were not measured again. Four threads after the long prompt were never measured in a full campaign, and that favours pinfer: [docs/RESULTS.md](docs/RESULTS.md) says why.

| Model | Quant | Test | pinfer tok/s, day 1 / day 2 (T) | llama.cpp tok/s, day 1 / day 2 (build, T) | Ratio [95 % CI] | In words | % of ceiling, pinfer / llama.cpp | Peak RSS MiB, pinfer / llama.cpp |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | Q8_0 | pp512 | 217.73 / 216.97 (4) | 195.27 / 195.25 (default, 4) | 1.113 [1.110, 1.121] | pinfer faster | 31 % / 28 % | 1561 / 1438 |
| Qwen3-0.6B | Q8_0 | tg128 | 19.51 / 19.50 (1) | 18.50 / 18.44 (default, 2) | 1.056 [1.052, 1.060] | pinfer faster | 90 % / 89 % | 1561 / 1438 |
| Qwen3-0.6B | Q8_0 | tg128@d2048 | 10.99 / 10.95 (3) | 4.80 / 4.75 (pthread, 3, flash attention on) | 2.298 [2.273, 2.310] | not the claim | 75 % / 33 % | 1561 / 1773 |
| Qwen3-0.6B | Q8_0 | tg128@d2048 | 10.99 / 10.95 (3) | 8.93 / 8.91 (pthread, 3, flash attention off) | 1.230 [1.216, 1.239] | pinfer faster | 75 % / 61 % | 1561 / 1831 |
| Qwen3-0.6B | Q4_0 | pp512 | 216.46 / 216.54 (4) | 224.89 / 225.16 (default, 4) | 0.962 [0.957, 0.969] | pinfer slower | 31 % / 32 % | 844 / 796 |
| Qwen3-0.6B | Q4_0 | tg128 | 32.78 / 32.83 (2) | 33.45 / 33.42 (pthread, 2) | 0.981 [0.978, 0.983] | parity | 84 % / 86 % | 844 / 796 |
| Qwen3-0.6B | Q4_0 | tg128@d2048 | 15.28 / 15.24 (3) | 5.43 / 5.45 (pthread, 3, flash attention on) | 2.806 [2.748, 2.825] | not the claim | 69 % / 25 % | 908 / 1206 |
| Qwen3-0.6B | Q4_0 | tg128@d2048 | 15.28 / 15.24 (3) | 11.58 / 11.54 (pthread, 3, flash attention off) | 1.320 [1.306, 1.334] | pinfer faster | 69 % / 53 % | 908 / 1264 |
| Qwen3-1.7B | Q8_0 | pp512 | 93.76 / 93.94 (4) | 59.67 / 59.63 (pthread, 3) | 1.573 [1.568, 1.579] | pinfer faster | 43 % / 37 % | 4155 / 3875 |
| Qwen3-1.7B | Q8_0 | tg128 | 7.06 / 7.06 (1) | 7.02 / 7.02 (pthread, 2) | 1.006 [1.003, 1.008] | parity | 94 % / 97 % | 4155 / 3875 |
| Qwen3-1.7B | Q8_0 | tg128@d2048 | 5.06 / 5.06 (3) | 3.27 / 3.28 (pthread, 3, flash attention on) | 1.546 [1.540, 1.551] | not the claim | 82 % / 53 % | 4155 / 4068 |
| Qwen3-1.7B | Q8_0 | tg128@d2048 | 5.06 / 5.06 (3) | 4.85 / 4.84 (pthread, 3, flash attention off) | 1.045 [1.041, 1.052] | pinfer faster | 82 % / 78 % | 4155 / 4104 |
| Qwen3-1.7B | Q4_0 | pp512 | 92.18 / 91.84 (4) | 94.92 / 94.97 (pthread, 4) | 0.969 [0.967, 0.974] | pinfer slower | 42 % / 44 % | 2218 / 2086 |
| Qwen3-1.7B | Q4_0 | tg128 | 11.94 / 11.89 (2) | 12.96 / 12.89 (pthread, 2) | 0.922 [0.920, 0.926] | pinfer slower | 88 % / 95 % | 2218 / 2086 |
| Qwen3-1.7B | Q4_0 | tg128@d2048 | 8.00 / 8.03 (3) | 4.24 / 4.25 (pthread, 3, flash attention on) | 1.888 [1.885, 1.893] | not the claim | 76 % / 40 % | 2218 / 2434 |
| Qwen3-1.7B | Q4_0 | tg128@d2048 | 8.00 / 8.03 (3) | 7.28 / 7.29 (pthread, 3, flash attention off) | 1.100 [1.090, 1.108] | pinfer faster | 76 % / 69 % | 2218 / 2469 |

Medians of each day. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`; after the long prompt only `pthread`), each at its best T: the geometric mean of the two days' ratios. A cell counts as faster or slower only from 3% on and if both days show it, and gets no claim if the days differ too much; parity means that the difference is smaller. **After the long prompt (tg128@d2048) the claim is the smaller of two leads:** against llama.cpp's default, flash attention on, and with it off. The ceiling is measured memory read bandwidth for tg and the measured SDOT peak for pp, at the same thread count; tg128@d2048 counts the KV cache that it reads as well.

Fused multiply-add changes the last digits of the output. It passed both full-text accuracy checks and failed one smaller check, because of a single token ([fast-math.md](docs/fast-math.md)). Both days, the engine before it (891e21e) and that engine's full campaign on one to four threads: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).

<!-- results:end -->

## Licence

MIT, see [LICENSE](LICENSE). Parts that follow llama.cpp are credited in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). No model weights or datasets are stored in this repository. Scripts download them at pinned revisions under their own licences.
