# How close can a Raspberry Pi 5 get to its limits when it runs a language model?

This post is about an engine that runs language models, written from scratch in Rust for one machine, the Raspberry Pi 5. AI sessions (Claude) wrote the code under my direction. The engine is measured against llama.cpp, a widely used engine, on the same board, with the same model files and the same Linux kernel. The question is what limits each of them.

The short version:

1. Generating text is limited by memory bandwidth. Reading the prompt is limited by arithmetic. They need different optimisations and different thread counts.
2. At their best thread counts, my engine generates text with the 1.7B model at 0.90 times llama.cpp's speed in 4-bit form and at 1.03 times in 8-bit form, which a later repeat put at 1.00. It reads prompts at 1.47 times llama.cpp's speed in 8-bit, but only at 0.90 times in 4-bit. Much of the 8-bit lead comes from one constant in llama.cpp (section 4).
3. On the 1.7B model it predicts a test text as well as llama.cpp does, within half a percent, by a rule that I fixed before seeing the result.
4. After a prompt of 2,048 tokens it generates text 1.03 to 1.26 times as fast as llama.cpp with its better setting, both on three threads. I left out four threads, and that favours my engine.

## 1. The question

A Raspberry Pi 5 has four Cortex-A76 cores and one memory bus. How close can language model inference get to what that hardware can do, and what stops it?

"Tokens per second" alone can't answer that. Twelve tokens per second might be excellent or poor, depending on the model's size and the machine. So I measured the machine's limits first and then expressed each speed as a share of the limit.

The engine is called pinfer. It loads model files in llama.cpp's GGUF format, turns text into tokens, remembers earlier tokens in a cache (the KV cache), and does its matrix products with the processor's vector instructions (NEON). The models are Qwen3 0.6B and 1.7B, each in 8-bit (Q8_0) and 4-bit (Q4_0) form.

The comparison is llama.cpp b13385, built twice: with OpenMP, a common library for running threads, and with its own thread pool. In the main comparisons pinfer has to face the faster of the two. The extra tests use only the build with its own thread pool. At those settings the two builds had differed by at most 1.4 %. The accuracy tests use the OpenMP build.

Unless I say otherwise, the prompt has 512 tokens, 128 tokens are generated, and each speed is the median of ten runs, with the engines taking turns. The clock was held at 2.4 GHz, the fan ran at full speed, the threads were kept on fixed cores, and every run started at 55 °C or less. The board has 8 GB of memory and runs Ubuntu 24.04 with a kernel that I built myself (6.12.105, 16K memory pages). Its memory is spread over eight emulated NUMA nodes, which can affect the bandwidth. llama.cpp was compiled on the Pi for the Pi's own processor, with its 16-bit cache and without the optional KleidiAI code, which I didn't test.

## 2. Measuring the ceilings

Two limits matter:

- **Read bandwidth:** how many bytes per second the cores can pull from memory.
- **SDOT peak:** how many 8-bit operations per second the cores can do when all the data is already in registers. SDOT is the processor's instruction for this. A multiplication and an addition count as two operations.

Both are measured on the board at the start and end of every measurement session, not taken from a datasheet.

| Threads | Read bandwidth, GB/s | SDOT peak, GOP/s |
|---|---|---|
| 1 | 13.85 | 154 |
| 2 | 13.12 | 307 |
| 3 | 12.59 | 461 |
| 4 | 12.44 | 614 |

The two columns behave differently. The SDOT peak grows with every core. The read bandwidth doesn't grow at all: one core can already use up the bus that all four share. Most of what follows comes from that difference.

The usual names are prefill for reading the prompt, decode for generating text, and roofline for a plot of speeds against these two limits:

![Both engines against the measured limits](fig-roofline.svg)

## 3. Generating text hits the memory wall

To produce one token, the engine reads every weight once. For the 1.7B model in 4-bit form that is about a gigabyte per token. It does very little arithmetic with each byte, so the cores mostly wait for memory.

That makes the ceiling easy to calculate: read bandwidth divided by bytes per token. pinfer reaches 84 % of it for the 1.7B model in 4-bit form, and llama.cpp reaches 94 %, both on two threads.

It also means that more cores stop helping early. The 1.7B model in 4-bit form is fastest on two threads in both engines, and adding a third and fourth makes both slower. One thread isn't quite enough there, probably because each byte holds two weights and so needs twice as much arithmetic. In 8-bit form pinfer is fastest on one thread, and llama.cpp is about equally fast on one and two. Three or four threads make both slower.

![Tokens per second against threads, for the prompt and for generation](fig-threads.svg)

In 8-bit form the two engines are nearly equal at their best: pinfer's median is 1.03 times llama.cpp's, just over the 3 % below which I count no difference. A repeat inside an extra test, with five runs and one llama.cpp build, gave 1.00. So I treat the two as equal here. In 4-bit form llama.cpp is ahead. In both forms the engines are close on one core, and llama.cpp pulls ahead as threads are added. That fits an explanation in which the cores share the bus less efficiently in my engine. Timers inside pinfer fit this too, but they don't prove it.

## 4. Reading the prompt is an arithmetic problem

A prompt arrives all at once, so its tokens can be processed in blocks. pinfer reads a piece of the weights into the cache and uses it for 128 tokens before it moves on. Each byte from memory now feeds far more arithmetic, and the limit moves from the bus to the cores.

Here a third and fourth core do help, and the right ceiling is the SDOT peak. pinfer reaches 39 % of it for the 1.7B model in 8-bit form. Part of the gap comes from the way I count: attention and the other steps that aren't weight matrices take time, but don't count as work here. The larger part is pinfer's own matrix code. Even inside the matrix products it reaches only about half of the peak.

The comparison with llama.cpp depends on the format, and both halves belong in the result. In this version of llama.cpp the 4-bit prompt code is hand-written assembly that handles 16 tokens at a time, and the 8-bit code is a simpler vector loop that handles 4. That probably explains much of the difference, but I haven't profiled llama.cpp's prompt code.

- **8-bit, 1.7B:** 1.47 times llama.cpp's speed, each at its best thread count.
- **4-bit, 1.7B:** 0.90 times. llama.cpp is faster.
- **0.6B:** 1.00 times in 8-bit, so no difference, and 0.86 times in 4-bit, where llama.cpp is faster.

With the same number of threads on both sides, one to three, the 8-bit lead on the 1.7B model is only 1.09 to 1.15 times. The rest comes from the fourth thread, which helps pinfer but not llama.cpp.

There is a flattering number that I don't use as a headline. At four threads in 8-bit form, pinfer is 2.14 times as fast as llama.cpp on the 1.7B model. But llama.cpp gets *slower* there when it goes from three threads to four. The fair comparison lets each engine use its best thread count.

I didn't know why, so I tested it. llama.cpp cuts each weight matrix into four pieces per thread. With this model and four threads, those pieces are too large for the Pi's caches, and the cores wait for memory. I changed one line so that it cuts 16 pieces. On four threads it then read the prompt at 79.1 tokens per second instead of 41.9. Its best without the change was 59.5, on three threads.

**That takes away most of my 8-bit lead.** Against the changed version it would be roughly 1.09 times instead of 1.47. The newer engine in the repository would be at about 1.19 times instead of 1.57. Both are rough figures, because the speeds come from different sessions. The test was a small one, with one model size and one prompt length ([llama-four-threads.md](llama-four-threads.md)). Everywhere else in this article, llama.cpp is the version as it ships.

## 5. One thread count is wrong for both

If prompts want four threads and generation wants one or two, a single `--threads` setting is always wrong for one of them. The table shows pinfer. llama.cpp behaves in much the same way. The differences are in 8-bit form with the 1.7B model: there its prompts are fastest on three threads, and it generates about equally fast on one and two. With the 0.6B model its 8-bit prompts are fastest on four.

| pinfer, 1.7B model | Best threads, prompt | Best threads, generation | Lost if both use 4 |
|---|---|---|---|
| Q8_0 | 4 | 1 | generation 23 % slower |
| Q4_0 | 4 | 2 | generation 15 % slower |

Both engines accept a separate thread count for each phase. In llama.cpp `-t` sets the threads for generating and `-tb` those for the prompt. In pinfer `-t` sets those for the prompt and `--threads-decode` those for generating. The table comes from runs with one count for both phases. I haven't measured the split setting, because in the build tested here some matrix products ignore `--threads-decode` and stay on the prompt's thread count. The output is the same either way. The repository has a fix now, but the measured build doesn't.

I expect the same on other boards where all cores share one memory bus, but I have only tested this one. Finding out needs no new code, only a measurement on your own board.

## 6. What the profile led to

pinfer can fuse neighbouring steps, so that data is used again while it is still in the cache. It has five such fusions, and I tested each one separately, with ten interleaved runs per variant and a rule that anything under 3 % counts as "no gain".

| Fusion (1.7B Q4_0, two threads) | Speed against none | Verdict |
|---|---|---|
| Two feed-forward matrices together with their activation | 1.039× | faster |
| Output layer with token selection | 1.014× | parity |
| Normalisation with quantisation | 1.006× | parity |
| Position encoding with the cache write | 1.001× | parity |
| Query, key and value matrices in one pass | 0.995× | parity |
| All five | 1.058× | faster |

One of the five was worth building on its own. The profile explains part of this: without fusions the matrix products already take 95.7 % of the time of a generated token, so fusing the small steps can win very little. It doesn't explain why reading query, key and value in one pass gained nothing.

"None" in this table is the new code path with every fusion switched off. The engine's older, more general code was 1.1 % faster than that, so against the older code all five together gain 4.6 %, not 5.8 %.

The prompt looks different. There attention takes about 14 % of the time on the 1.7B model and 31 % on the 0.6B model:

![Where pinfer's time goes](fig-time.svg)

## 7. Is it still the same model?

A fast engine that computes something slightly different is not an achievement. I compared the two engines' predictions in two ways, on the 1.7B model. These tests ran on an earlier build. The engine measured in this post is a later one, and on the Pi its output for two short prompts was byte-identical to the earlier one's.

All speeds in this article belong to the engine I measured then. The one in the repository has changed since. It now uses fused multiply-add, which changes the last digits of its output. I measured its prompt speed separately: [RESULTS.md](RESULTS.md) has the figures. It passed the perplexity test below in both formats, but it failed one of the smaller accuracy checks on the 8-bit model, because of a single token. The details are in [fast-math.md](fast-math.md).

**Perplexity** says how well a model predicts the next token of a real text. Lower is better. I measured it on the whole wikitext-2 test set, 148,920 scored tokens. My rule was that the entire 95 % confidence interval of the ratio must lie between 0.995 and 1.005.

| Format | llama.cpp | pinfer | Ratio | 95 % interval |
|---|---|---|---|---|
| Q8_0 | 17.1037 | 17.1026 | 0.99994 | 0.99940 to 1.00046 |
| Q4_0 | 21.3755 | 21.3913 | 1.00074 | 0.99960 to 1.00184 |

Both pass. This shows equivalence within half a percent on this text. It doesn't show that the numbers are identical, and they aren't. In 4-bit form the interval contains 1 only because of one of the 584 chunks, on which pinfer did better. Without that chunk the interval is 1.00000 to 1.00204, which still passes.

The 4-bit file predicts this text clearly worse than the 8-bit file, and by about the same amount in both engines. That is the price of the smaller format, not of the engine.

![Perplexity ratio with its interval inside the allowed range](fig-perplexity.svg)

**The distance between the two engines' predictions** (KL divergence), on the first 40 chunks. Any two correct programs differ a little through rounding, so I needed a yardstick: llama.cpp against itself. It can compute attention, the step in which a token looks back at the earlier ones, as separate operations or in one combined function. The combined one is called flash attention and is its default. I measured the distance between the two. pinfer differs from llama.cpp by 0.995 times that distance in 8-bit form and 1.121 times in 4-bit form. My limit was 1.5.

On a few chunks of 4-bit text the engines differ by much more than on the rest, in both directions. llama.cpp's own score for a chunk can move by as much when I change its attention setting or run it on a PC, so differences of that size aren't special to pinfer. One chunk stays unexplained: the one that I left out above, on which pinfer did better.

## 8. What went wrong

This is the part that most benchmark posts leave out.

**My first accuracy rule was bad.** It would have rejected two equally good engines about one time in ten, by chance alone. I replaced it with the equivalence test above, and did so before the data existed. Doing it afterwards would have made the test worthless.

**A perplexity that was too low.** One table said 17.37 where the truth was 17.84. I had computed it from a file that stores clamped probabilities. The direct run exposed it.

**A finished run that wasn't.** A script took a run that had stopped at 12 of 40 chunks for complete, because the phrase it searched for also appears in the table header. Now a step counts only after a recorded clean exit, and the table counts the chunks itself.

**Heat.** Within eight minutes of starting my accuracy runs, the Pi was at 84 °C with its fan at full speed, and the firmware had begun to lower the clock. Heat changes how long a calculation takes and not its result, so for these runs it was enough to pause the engine whenever it got too hot. For speed runs it matters a lot. There, any run that passes 75 °C is thrown out.

That rule cost me part of my own test plan. While reading a 2048-token prompt on four threads, pinfer broke the limit in all six pilot runs of the 1.7B model, with a peak of 78.2 °C. llama.cpp's runs with the same settings stayed below it. I could have raised the limit. Instead I dropped four threads from the long-prompt test (section 9), for both engines and both models, although the pilot had only run the larger one. **This favours pinfer:** in the pilot, llama.cpp was faster on four threads than on three, in 4-bit and in 8-bit form (one run each).

**A bug that every correctness test missed.** The same pilot showed that pinfer generated text far too slowly after a long prompt. The cause was one line: the attention step gave its thread pool a single piece of work, so one core did everything while the others waited. The output was correct on every thread count, so every correctness test passed. After a short prompt attention takes so little time that I didn't notice it in the short benchmarks.

After the fix I repeated the short-prompt half of the campaign on the new build, instead of mixing old and new numbers. After two more changes, faster prompt code and a new cache layout, I ran it once more, this time with the long prompts. The speeds in sections 2 to 5 and 9 come from that last round and its extra tests. There is now a test that checks how many threads the attention step uses.

**And a check that checked nothing.** To prove that the fix didn't change the output, I compared the two builds on the Pi and got identical results. But the comparison tool used one thread unless told otherwise, and the fix was about using several. The repeated check, on one to four threads, also came out identical. This time it meant something.

## 9. After a long prompt

Everything so far started from an empty conversation. In this test, the engine first reads a prompt of 2,048 tokens, and only the 128 tokens it writes after that are timed. I tested one to three threads, and both engines were fastest on three. Tokens per second:

| Model | Format | pinfer | llama.cpp | Ratio (95 % interval) |
|---|---|---|---|---|
| 0.6B | 8-bit | 10.77 | 4.89 | 2.20 (2.17 to 2.23) |
| 0.6B | 4-bit | 14.74 | 5.57 | 2.64 (2.61 to 2.66) |
| 1.7B | 8-bit | 4.99 | 3.27 | 1.53 (1.52 to 1.53) |
| 1.7B | 4-bit | 7.80 | 4.24 | 1.84 (1.83 to 1.85) |

**This table flatters pinfer.** llama.cpp ran with its default settings, and one of them, flash attention, turned out to be the slower choice here. In a separate test on three threads, with five runs per case and one llama.cpp build, I turned it off:

| Model | Format | llama.cpp, default | llama.cpp, flash attention off | pinfer | pinfer against "off" (95 % interval) |
|---|---|---|---|---|---|
| 0.6B | 8-bit | 4.75 | 8.88 | 10.62 | 1.197 (1.170 to 1.204) |
| 0.6B | 4-bit | 5.40 | 11.55 | 14.58 | 1.262 (1.255 to 1.265) |
| 1.7B | 8-bit | 3.26 | 4.84 | 4.99 | 1.032 (1.028 to 1.037) |
| 1.7B | 4-bit | 4.23 | 7.26 | 7.81 | 1.075 (1.061 to 1.086) |

With flash attention off, llama.cpp generates text 1.48 to 2.14 times as fast as with it on. pinfer still leads in all four cases, but only by 3 to 26 %. That is the fairer comparison, and the one to quote. Without a long prompt it's the other way round, and the default is llama.cpp's better setting. Turning flash attention off lowered its speed to between 0.46 and 0.70 times the default when it read a 512-token prompt, and to between 0.82 and 0.96 times when it generated text without a long prompt. So the other sections compare pinfer with llama.cpp's defaults.

Where does the difference come from? From attention, not from the weights. On three threads and with llama.cpp's defaults, the long prompt made each new token take 28 to 34 ms longer in pinfer and 147 to 152 ms longer in llama.cpp. Those ranges cover both models and both formats. They are narrow, although the four files differ in size by a factor of five, so the extra time hardly depends on the weights.

The part that grows with the prompt is attention, where every new token is compared with everything before it. What the engine stores for that is equally large in all four cases. Reading it takes only about 19 ms per token at the memory speed from section 2, so memory traffic alone can't explain llama.cpp's extra time. All of this points to the computing in attention, and a profile of llama.cpp confirms it. (It was one run per case, so it shows where the time goes, but gives no speeds to quote.) Of the time that the long prompt adds, 86 to 89 % is spent in llama.cpp's flash attention function and the dot products it uses. Another 10 to 11 % is threads waiting for each other, and at most about 2 % goes into the weights. The second test fits this: turning flash attention off changes only the attention step, and it saves 98 to 100 ms per token in all four cases. The times with and without the long prompt come from separate blocks of the campaign, which for the 1.7B model ran on different days.

The same extra time also explains why the ratio is larger for the smaller model and for the 4-bit form: with fewer weights to read, attention is a larger part of each token.

The table leaves out four threads, and that favours pinfer (section 8 says why). With flash attention off, pinfer's lead with the 1.7B model is so small that a fourth thread could turn it around. I haven't measured that.

## 10. Limits

- One board, one cooler, one room.
- One model family in two sizes, and two number formats. I didn't test the widely used Q4_K_M format.
- One fixed llama.cpp version. A newer one may be faster.
- Except in the extra tests of section 9, llama.cpp ran with its default, flash attention on. Without a long prompt I tested the other setting with only one of the two llama.cpp builds and only at the thread counts where each engine had been fastest: one and two for generating, three and four for reading.
- The intervals cover the spread within one campaign, not between two. The extra tests also repeated all eight comparisons without a long prompt, with five runs and one llama.cpp build. The ratios moved by up to 0.05, and seven of the eight landed outside the interval of the main campaign. So read a lead of 3 % as "about equal".
- Accuracy was tested in full on one text and on the 1.7B model only.
- The best thread count is picked from the same runs that are reported, and the confidence intervals don't include that choice.
- Without a long prompt, pinfer uses more memory: 1.06 to 1.09 times llama.cpp's peak. After a 2,048-token prompt it is 0.75 to 1.02 times.
- Still open: in 8-bit form, rearranging the weights in memory speeds up one thread but slows down several. The new order itself explains most of that. I don't know what about it costs the time.

## 11. Reproduce it

The speeds in sections 2 to 5 and 9 can be recomputed from the raw logs in the repository. A script generates the tables, and a check fails if one of those numbers, here or in the README, no longer matches the data. The logs behind sections 6 to 8 are there too, but no check covers those sections completely. The measurement rules, including the limits a run must respect, were written down before the runs: [METHOD.md](METHOD.md). All results: [RESULTS.md](RESULTS.md).

The speeds come from results campaign v3 (`results-v3a`, `results-v3b`, and for section 9 also `results-v3c-d2048`, `results-v3d-d2048`, `results-v3e-fa-d2048`, `results-v3f-fa-tg128` and `results-v3g-fa-pp512`). The fusion test and its profile in section 6 and the accuracy tests in section 7 were run on earlier builds. The stories in section 8 and the repeat below have runs of their own.

To repeat one of the ratios on your own Pi 5, check out commit `6f5b9be` in a clone of the repository and run [harness/repro.sh](../harness/repro.sh). That commit holds the engine measured here. The newest version has a changed engine with other speeds, so its ratios won't match mine; the [README](../README.md) has its numbers, from two later campaigns. The script builds both engines, takes turns between them and prints your ratio beside mine. On my own board, from a clean clone and with the build of the previous campaign (v2), it gave 0.910 (95 % interval 0.902 to 0.915) for 4-bit generation with the 1.7B model. That campaign's own ratio was 0.908. That run used engines that were already built, so the script's build step has been tested on a PC but not on a Pi. The log is in `data/raw/repro-pi-20261225/`.
