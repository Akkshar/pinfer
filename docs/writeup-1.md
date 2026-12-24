# A prefill and decode roofline for LLM inference on the Raspberry Pi 5, and what a from-scratch engine learns from it

> **Draft of 2026-12-24. Not published.** Every `[M9: …]` is a gap for a number from results campaign v2, which was still running when this was written. Sentences marked `(check)` state an expectation that the campaign has to confirm; if it doesn't, the sentence goes. Every speed comes from M9, except the fusion test and profile in section 6, which come from earlier campaigns of their own. The figures are generated from the older build's data until v2 is in. Outline: [writeup-1-outline.md](writeup-1-outline.md).

I wrote an LLM inference engine from scratch in Rust for one machine, the Raspberry Pi 5, and measured it against llama.cpp on the same board, with the same model files and the same kernel. This post is about what limits each of them.

The short version:

1. Generating text is limited by memory bandwidth. Reading the prompt is limited by arithmetic. They need different optimisations and different thread counts.
2. At their best thread counts, my engine generates at [M9: Q4_0 tg128 ratio, 1.7B] of llama.cpp's speed in 4-bit and [M9: Q8_0 tg128 ratio, 1.7B] in 8-bit. It reads prompts at [M9: Q8_0 pp512 ratio, 1.7B] in 8-bit, but only [M9: Q4_0 pp512 ratio, 1.7B] in 4-bit.
3. On the 1.7B model its answers are as good as llama.cpp's, by a rule that I fixed before seeing the result.

## 1. The question

A Raspberry Pi 5 has four Cortex-A76 cores and one memory bus. How close can language model inference get to what that hardware can do, and what stops it?

"Tokens per second" alone can't answer that. Twelve tokens per second might be excellent or poor, depending on the model's size and the machine. So I measured the machine's limits first and then expressed each speed as a share of the limit.

The engine is called pinfer. It loads GGUF files, tokenizes, keeps a KV cache, samples, and does its matrix products in hand-written NEON code. The models are Qwen3 0.6B and 1.7B, each in 8-bit (Q8_0) and 4-bit (Q4_0) form. The comparison is llama.cpp b13385, built twice: with OpenMP and with its own thread pool. In every comparison pinfer has to face the faster of the two.

## 2. Measuring the ceilings

Two limits matter:

- **Read bandwidth:** how many bytes per second the cores can pull from memory.
- **SDOT peak:** how many 8-bit multiply-adds per second the cores can do when all the data is already in registers.

Both are measured on the board at the start and end of every measurement session, not taken from a datasheet.

| Threads | Read bandwidth, GB/s | SDOT peak, GOP/s |
|---|---|---|
| 1 | [M9] | [M9] |
| 2 | [M9] | [M9] |
| 3 | [M9] | [M9] |
| 4 | [M9] | [M9] |

The two columns behave differently. The SDOT peak grows with every core. The read bandwidth doesn't grow at all: one core can already use up the bus that all four share. (check) Most of what follows comes from that difference.

![Both engines against the measured limits](fig-roofline.svg)

## 3. Generating text hits the memory wall

To produce one token, the engine reads every weight once. For the 1.7B model in 4-bit form that is about a gigabyte per token. It does very little arithmetic with each byte, so the cores mostly wait for memory.

That makes the ceiling easy to calculate: read bandwidth divided by bytes per token. pinfer reaches [M9: % of ceiling, 1.7B Q4_0 tg128] of it and llama.cpp reaches [M9: same, llama.cpp].

It also means that more cores stop helping early. The 1.7B model in 4-bit form is fastest on two threads in both engines, and adding a third and fourth makes both slower. In 8-bit form one thread is already enough for both, and more threads only make them slower. (check)

![Tokens per second against threads, for the prompt and for generation](fig-threads.svg)

In 8-bit form the two engines are about equal. In 4-bit form llama.cpp is ahead: on one core the two are close, and the gap opens as threads are added. (check) That fits an explanation in which the cores share the bus less efficiently in my engine. The profile is consistent with it but doesn't prove it.

## 4. Reading the prompt is an arithmetic problem

A prompt arrives all at once, so its tokens can be processed in blocks. pinfer reads a piece of the weights into the cache and uses it for 64 tokens before it moves on. Each byte from memory now feeds far more arithmetic, and the limit moves from the bus to the cores.

Here a third and fourth core do help, and the right ceiling is the SDOT peak. pinfer reaches [M9: % of SDOT peak, 1.7B Q8_0 pp512] of it. A full 100 % is out of reach, because attention and the other steps that aren't weight matrices take time without counting as work in this figure.

The comparison with llama.cpp depends on the format, and both halves belong in the result:

- **8-bit, 1.7B:** [M9: ratio, each at its best T] of llama.cpp's speed.
- **4-bit, 1.7B:** [M9: ratio]. llama.cpp is clearly faster. (check)
- **0.6B:** [M9: Q8_0 ratio] and [M9: Q4_0 ratio].

There is a flattering number that I don't use as a headline. At four threads in 8-bit form, pinfer is [M9: Q8_0 T=4 ratio] times as fast as llama.cpp. But llama.cpp gets *slower* there when it goes from three threads to four, and I don't know why. (check) The fair comparison lets each engine use its best thread count.

## 5. One thread count is wrong for both

If prompts want four threads and generation wants one or two, a single `--threads` setting is always wrong for one of them. pinfer therefore accepts a separate thread count for each phase.

| 1.7B model | Best threads, prompt | Best threads, generation | Lost if both use 4 |
|---|---|---|---|
| Q8_0 | [M9] | [M9] | [M9] |
| Q4_0 | [M9] | [M9] | [M9] |

This is the most portable result in this post. It needs no new kernel, only a measurement on your own board.

## 6. What the profile led to

pinfer can fuse neighbouring steps, so that data is used again while it is still in the cache. I built five such fusions and tested each one separately, with ten interleaved runs per variant and a rule that anything under 3 % counts as "no gain".

| Fusion (1.7B Q4_0, two threads) | Speed against none | Verdict |
|---|---|---|
| Two feed-forward matrices together with their activation | 1.039× | faster |
| Output layer with token selection | 1.014× | parity |
| Normalisation with quantisation | 1.006× | parity |
| Position encoding with the cache write | 1.001× | parity |
| Query, key and value matrices in one pass | 0.995× | parity |
| All five | 1.058× | faster |

One of the five was worth building on its own. The profile explains why: the matrix products take 96.9 % of the time of a generated token, so a fusion that only touches the rest has almost nothing to win.

The prompt looks different. There attention takes a large share of the time:

![Where pinfer's time goes](fig-time.svg)

## 7. Is it still the same model?

A fast engine that computes something slightly different is not an achievement. I compared the answers in two ways, on the 1.7B model.

**Perplexity** on the whole wikitext-2 test set, 148,920 scored tokens. My rule was that the entire 95 % confidence interval of the ratio must lie between 0.995 and 1.005.

| Format | llama.cpp | pinfer | Ratio | 95 % interval |
|---|---|---|---|---|
| Q8_0 | 17.1037 | 17.1026 | 0.99994 | 0.99940 to 1.00046 |
| Q4_0 | 21.3755 | 21.3913 | 1.00074 | 0.99960 to 1.00184 |

Both pass. This shows equivalence within half a percent on this text. It doesn't show that the numbers are identical, and they aren't.

![Perplexity ratio with its interval inside the allowed range](fig-perplexity.svg)

**The distance between the two engines' predictions** (KL divergence). Any two correct programs differ a little through rounding, so I needed a yardstick. I used llama.cpp against itself, with its flash attention switched off and on. pinfer differs from llama.cpp by 0.995 times that distance in 8-bit form and 1.121 times in 4-bit form. My limit was 1.5.

One thing is unexplained: on a few chunks of 4-bit text the engines differ by much more than on the rest, in both directions.

## 8. What went wrong

This is the part that most benchmark posts leave out.

**My first accuracy rule was bad.** It would have rejected two equally good engines about one time in ten, by chance alone. I replaced it with the equivalence test above, and did so before the data existed. Doing it afterwards would have made the test worthless.

**A perplexity that was too low.** One table said 17.37 where the truth was 17.84. I had computed it from a file that stores clamped probabilities. The direct run exposed it.

**A finished run that wasn't.** A script took a run that had stopped at 12 of 40 chunks for complete, because the phrase it searched for also appears in the table header. Now a step counts only after a recorded clean exit, and the table counts the chunks itself.

**Heat.** Within eight minutes of starting my accuracy runs, the Pi was at 84 °C with its fan at full speed, and the firmware had begun to lower the clock. Heat changes how long a calculation takes and not its result, so for these runs it was enough to pause the engine whenever it got too hot. For speed runs it matters a lot. There, any run that passes 75 °C is thrown out.

That rule cost me part of my own test plan. After a 2048-token prompt on four threads, pinfer broke the limit in all six pilot runs, with a peak of 78.2 °C. llama.cpp's runs with the same settings stayed below it. I could have raised the limit. Instead I dropped four threads from the long-prompt test, for both engines. **This favours pinfer:** in the pilot, llama.cpp was faster on four threads than on three, in 4-bit and in 8-bit form (one run each).

**A bug that every correctness test missed.** The same pilot showed that pinfer generated text far too slowly after a long prompt. The cause was one line: the attention step gave its thread pool a single piece of work, so one core did everything while the others waited. The output was correct on every thread count, so every correctness test passed. After a short prompt attention takes so little time that the short benchmarks didn't show it either.

I fixed it and then repeated the whole campaign on the new build, instead of mixing old and new numbers. There is now a test that checks how many threads really work.

**And a check that checked nothing.** To prove that the fix didn't change the output, I compared the two builds on the Pi and got identical results. But the comparison tool used one thread unless told otherwise, and the fix was about using several. The repeated check, on one to four threads, also came out identical. This time it meant something.

## 9. After a long prompt

[M9: tg128 at depth 2048, both models and formats, T = 1 to 3: table and two or three sentences. Needs blocks C and D, which run only if the second pilot stays below 75 °C. State next to the table that four threads were left out, why, and that this favours pinfer.]

## 10. Limits

- One board, one cooler, one room.
- One model family in two sizes, and two number formats.
- One fixed llama.cpp version. A newer one may be faster.
- Accuracy was tested in full on one text and on the 1.7B model only.
- The best thread count is picked from the same runs that are reported, and the confidence intervals don't include that choice.
- pinfer uses more memory: [M9: peak RSS ratio, lowest] to [M9: highest] times llama.cpp's.
- Still open: in 8-bit form, rearranging the weights in memory speeds up one thread but slows down several. The new order itself explains most of that. I don't know what about it costs the time.

## 11. Reproduce it

Every number above can be recomputed from the raw logs in the repository. A script generates the tables, and a check fails if a number in the README no longer matches the data. The measurement rules, including the limits a run must respect, were written down before the runs: [METHOD.md](METHOD.md). All results: [RESULTS.md](RESULTS.md).

To repeat one of the ratios on your own Pi 5, run [harness/repro.sh](../harness/repro.sh) in a clone of the repository. It builds both engines, takes turns between them and prints your ratio beside mine.
