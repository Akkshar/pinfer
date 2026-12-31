# Two speed-ups that change output bits

Fused multiply-add was merged into `main` on 28 December 2026 (190508b). No published speed uses it yet. The text below was written while it was a trial on the branch `fast-math`. The speed on the Pi was measured in the night of 26 to 27 December 2026 (below). On 28 December the user decided to keep fused multiply-add for the next engine version. The vector `exp` failed the speed rule and isn't used.

| Commit | Change | Replaces |
|---|---|---|
| fd55b43 | One fused multiply-add per step in the Q8_0 and Q4_0 matrix kernels and in attention | A multiply and an add, rounded separately |
| 981acd6 | A vector `exp` for softmax and SiLU (`pinfer-kernels/src/vexp.rs`), within 1.01 ulp | The C library's `exp`, one value at a time |

The branch `fast-math-fused` is this branch with the vector `exp` taken out again (981acd6 and c5e10ff reverted), because it failed the speed rule below. Its `crates` folder and `Cargo.lock` are identical to those of fd55b43 (git tree 65e0e05), so everything measured with "fused" applies to it.

The scalar and NEON code, the batch and one-token paths, and every thread count still give the same bits as each other. What changes is the last bits of the output against every earlier build, so M4's accuracy gates had to be run again.

## Accuracy

Run on the laptop (x86, scalar code), 2026-12-25, with `harness/fast_math_gates.sh`. The gates and limits are those of METHOD.md section 6, unchanged; llama.cpp's and the floor's logs are M4's (`data/raw/m4/`, not copied here). As a control, the old engine first reproduced M4's saved log-probabilities byte for byte. Logs: `data/raw/fast-math/`.

**"New engine" in this whole section means both changes together.** Fused multiply-add without the vector `exp` failed one of the gates; see [Accuracy of fused multiply-add alone](#accuracy-of-fused-multiply-add-alone).

**M4's gates, 9 chunks (2,295 tokens): all four models pass.** M4's value for the old engine in brackets.

| Model | G1, limit 1.05 | G2, limit 1.5 | G3, limit +1.0 pp |
|---|---|---|---|
| 0.6B Q8_0 | 0.982 (0.983) | 1.054 (1.048) | +0.35 (+0.26) |
| 0.6B Q4_0 | 1.001 (1.000) | 1.066 (0.994) | -0.44 (-0.09) |
| 1.7B Q8_0 | **1.045** (1.029) | 1.042 (1.062) | -0.35 (-0.17) |
| 1.7B Q4_0 | 1.009 (1.006) | 1.070 (0.938) | +0.04 (-0.39) |

1.7B Q8_0 passes G1 narrowly, but nine chunks can't place it: the 95 % interval of that ratio is [0.95, 1.14] (`harness/analysis/kld_pairs.py`, paired bootstrap over chunks).

**40 chunks (10,200 tokens), 1.7B,** loss against F16 relative to llama.cpp's, against M8's runs on the Pi:

| Model | Old engine | New engine | New / old |
|---|---|---|---|
| Q8_0 | 0.945 [0.878, 1.003] | 0.967 [0.902, 1.024] | 1.023 [0.983, 1.061] |
| Q4_0 | 1.000 [0.993, 1.006] | 1.001 [0.994, 1.007] | 1.001 [0.994, 1.007] |

So the narrow G1 result above is noise of a nine-chunk sample: on 40 chunks 1.7B Q8_0 is inside the 1.05 limit with its whole interval, and neither model's change against the old engine is distinguishable from zero. The new engine's loss is 2 % higher on Q8_0 as a point estimate. Perplexity went from 15.279 to 15.264 (Q8_0) and from 18.582 to 18.596 (Q4_0).

**Perplexity, old against new engine,** 0.6B, 40 chunks: Q4_0 ratio 0.99981 [0.99855, 1.00107], Q8_0 1.00059 [0.99907, 1.00211].

**Full text, 1.7B Q4_0: passed. 1.7B Q8_0: stopped at 124 of 584 chunks,** because the vector `exp` failed the speed rule below. The test is METHOD.md 6.4's, with its text (584 chunks), statistic, bootstrap, seed and limit unchanged: it passes if the whole 95 % interval of the perplexity ratio new engine / llama.cpp lies within 0.995–1.005, for each file on its own. New engine / old engine is reported too, without a limit. The rule was committed before any result (ea6f201).

| 1.7B file | PPL llama.cpp | PPL old engine | PPL new engine | new / llama.cpp | new / old | within 0.995–1.005 |
|---|---:|---:|---:|---|---|---|
| Q4_0 | 21.3755 | 21.3913 | 21.3962 | 1.00097 [0.99994, 1.00202] | 1.00023 [0.99914, 1.00131] | yes |
| Q8_0 | 17.1037 | 17.1026 | – | – | – | stopped |

The new engine runs on the laptop (`harness/fast_math_ppl.sh`); the old engine and llama.cpp are M8's runs on the Pi. That mix is sound because the old engine on the laptop repeats M8's Pi sums digit for digit; the script checks this on two chunks per file before it starts. The Q4_0 run was paused once and resumed, and all 584 chunks are there once. `harness/analysis/fast_math_ppl.py` evaluates it with M8's own code; the data are in `data/raw/fast-math/ppl/`.

## Speed on the Pi

**The rule, written while the test was running and before anyone had seen a number from it.** `pi/prefill-ab.sh` with `STAGES="tests fpp ftg"` runs three programs in six rounds, in changing order: the engine before the two changes, with the first change, and with both. It times 512-token prompts on four threads (all four models) and 48 generated tokens on two threads (1.7B). The figure is the median of the six ratios new / old within a round. A run counts under the usual gates: below 75 °C, no throttle bit, not killed.

- Each change is judged on its own: fused multiply-add against the engine before, vector `exp` against fused multiply-add.
- It passes if it gains at least 2 % (ratio 1.02 or more) on pp512 for **both** 1.7B files. That is the project's rule from [prefill-q4-plan.md](prefill-q4-plan.md): a smaller gain isn't kept.
- It fails if any of the six cells gets more than 1 % slower. If only one 1.7B file gains 2 %, the result is called mixed.
- A cell needs at least five valid pairs of six; otherwise the change isn't decided.

**Addition, written after the first result and before the extra runs (27 December).** In the cell pp512, 1.7B Q8_0, two runs of the engine before the changes went over 75 °C, which leaves four valid pairs, one too few. That one cell gets three more rounds (7 to 9), with all three programs and a cooler start (55 °C instead of 57 °C). Every valid pair of rounds 1 to 9 counts for the comparisons with the engine before. The vector `exp` against fused multiply-add had all six pairs in every cell, so its result stays that of rounds 1 to 6. The rule doesn't change.

`harness/analysis/fast_math_ab.py` applies this. Passing only means that a change may be kept: it also needs the accuracy checks above, and the user decides. These numbers are exploratory and never go into a published table; that would need a new campaign.

**Result of rounds 1 to 6** (108 runs, `data/raw/fast-math/pi/`; the ARM tests of the kernels and of the model pass on the Pi, no throttle bit). Medians in tokens per second, and the median [range] of the paired ratios:

| Test | Model | before | fused | fused + `exp` | fused / before | `exp` / fused | both / before |
|---|---|---:|---:|---:|---|---|---|
| pp512, T=4 | 1.7B Q8_0 | 86.09 | 92.72 | 94.41 | 1.075 [1.072, 1.084], n=4 | 1.019 [1.004, 1.023] | 1.093 [1.077, 1.103], n=4 |
| pp512, T=4 | 1.7B Q4_0 | 84.25 | 91.42 | 92.79 | 1.078 [1.074, 1.091] | 1.015 [0.989, 1.037] | 1.099 [1.064, 1.114] |
| pp512, T=4 | 0.6B Q8_0 | 194.09 | 213.32 | 227.30 | 1.104 [1.088, 1.141] | 1.059 [1.029, 1.078] | 1.171 [1.149, 1.189] |
| pp512, T=4 | 0.6B Q4_0 | 192.79 | 214.61 | 223.94 | 1.118 [1.088, 1.134] | 1.044 [1.036, 1.072] | 1.170 [1.154, 1.181] |
| tg48, T=2 | 1.7B Q8_0 | 6.44 | 6.42 | 6.48 | 0.998 [0.983, 1.013] | 1.008 [0.999, 1.010] | 1.006 [0.992, 1.017] |
| tg48, T=2 | 1.7B Q4_0 | 11.83 | 11.82 | 11.96 | 1.001 [0.985, 1.007] | 1.016 [0.993, 1.028] | 1.010 [0.999, 1.024] |

**Result of rounds 7 to 9** (9 runs, all valid, 73.3 °C at most, `data/raw/fast-math/pi/extra/`), together with rounds 1 to 6, for pp512 on 1.7B Q8_0:

| Comparison | Median [range] | Valid pairs |
|---|---|---:|
| fused / before | 1.076 [1.072, 1.084] | 7 of 9 |
| both / before | 1.094 [1.018, 1.103] | 7 of 9 |

**Verdict**

- **Fused multiply-add: passes.** It gains 7.6 % and 7.8 % on the 1.7B files, and no cell is more than 1 % slower.
- **Vector `exp`: fails.** It gains 1.9 % and 1.5 % on the 1.7B files, under the 2 % asked for. On the 0.6B files it gains 5.9 % and 4.4 %, which the rule doesn't count. Counting rounds 7 to 9 too would give 1.018 on 1.7B Q8_0, so the verdict would be the same.
- One run in round 9 (1.7B Q8_0 with both changes) was slow for no known reason: 87.9 tokens/s, where the other eight gave 93.2 to 95.0. It passed every gate, so it counts; it is the low end of the range above.
- Generating tokens gets neither faster nor slower than the runs can show.

## Accuracy of fused multiply-add alone

**The rule, written before any of these runs (27 December).** The vector `exp` failed the speed rule, so the user chose to measure the engine with fused multiply-add only: the source of fd55b43, the program called "fused" in the speed test. Nothing measured with both changes counts here.

1. M4's gates G1 to G3 on nine chunks, for all four models, with the limits above. The one-token path and the batch path on 1 and 4 threads must give the bytes of the 8-thread run.
2. The full text (584 chunks) for both 1.7B files: the whole 95 % interval of the perplexity ratio new engine / llama.cpp within 0.995–1.005, for each file on its own.

It passes only if all of this passes. The 40-chunk comparison and new engine / old engine are reported without a limit. If a gate fails, also narrowly, the full text isn't run, and the user decides what happens next.

**Result (27 December): gate G1 fails on 1.7B Q8_0, so the check isn't passed.** The other three models pass every gate. Value of the old engine in brackets; data in `data/raw/fast-math/fused-only/`.

| Model | G1, limit 1.05 | G2, limit 1.5 | G3, limit +1.0 pp |
|---|---|---|---|
| 0.6B Q8_0 | 0.999 (0.983) | 1.101 (1.048) | +0.78 (+0.26) |
| 0.6B Q4_0 | 1.001 (1.000) | 1.025 (0.994) | +0.17 (-0.09) |
| 1.7B Q8_0 | **1.178, fails** (1.029) | 1.116 (1.062) | -0.04 (-0.17) |
| 1.7B Q4_0 | 1.007 (1.006) | 0.984 (0.938) | +0.52 (-0.39) |

The old engine reproduced M4's file byte for byte, and on all four models the one-token path and the batch path on 1 and 4 threads give the bytes of the 8-thread run.

**The failure comes from one token of 2,295.** At token 36 of the first chunk the loss against F16 is 1.21; without that token G1 would be 1.035. It isn't special to fused multiply-add (`harness/analysis/kld_worst_token.py`, output in `fused-only/worst-token.txt`):

| Run, 1.7B Q8_0 | Loss at that token | G1 on nine chunks | without that token |
|---|---:|---:|---:|
| llama.cpp | 0.19 | 1 | 1 |
| old engine | 0.26 | 1.030 | 1.021 |
| both changes | 0.27 | 1.045 | 1.036 |
| fused multiply-add | 1.21 | 1.178 | 1.035 |
| old engine with an f32 KV cache | 1.57 | 1.184 | 0.993 |

It is the worst token of every run, llama.cpp's too. The old engine jumps there in the same way when only its cache gets more precise; M4 recorded that on 20 December (`data/raw/m4/SUMMARY.md`). So the likely reason is that this one prediction tips over at the smallest change in rounding, and not a defect in the new code. That was found after the result, so it explains the failure and doesn't lift it.

**40 chunks, 1.7B, reported without a limit** (they contain the nine chunks and that token):

| Model | fused / llama.cpp | fused / old engine |
|---|---|---|
| Q8_0 | 0.973 [0.935, 1.015] | 1.030 [0.966, 1.118] |
| Q4_0 | 1.002 [0.996, 1.008] | 1.002 [0.996, 1.009] |

**After the failed gate the full text wasn't run.** `harness/fast_math_gates.sh` ignored the verdict in `gates.md` and reported success, so the full-text script started. It was stopped during the first Q8_0 chunk, before it had scored anything with the new engine. The gate script now reads the verdict.

**The user's decision (27 December, 16:04): run the full text anyway.** The rule above says that a failed gate ends the check, so this departs from it, and it was decided with the gate's result and its cause known. Written before the new engine has scored any chunk of the full text:

- The gate stays failed. Whatever the full text shows, the check as a whole isn't passed by its own rule.
- Everything else about the full text stays as in point 2: the same program (fd55b43), all 584 chunks, both 1.7B files, the same statistic, bootstrap and seed, and the whole 95 % interval of new engine / llama.cpp within 0.995–1.005 for each file.
- Both files are run and reported, also if the first one fails. A run that doesn't finish is reported as unfinished, not as a result.
- Whether the speed-up is kept is a separate decision of the user, made with both results in view.
- Added at 18:05, with 35 of 584 Q8_0 chunks scored at 8 threads: the thread count may differ between chunks, because it doesn't change the output. When the run resumes, it scores chunks 0 and 1 again with 14 and with 12 threads. It uses the fastest of the three counts, and only if both chunks give the same digits as before. The results file notes the thread count at each resume.

**Result of the full text (28 December): both 1.7B files pass.** All 584 chunks of both files, `data/raw/fast-math/fused-only/ppl/`. Before each file, the old engine gave M8's rows from the Pi digit for digit on two chunks. Q8_0's first 35 chunks ran on 8 threads and everything else on 14, after chunks 0 and 1 had given the same digits on 14 and on 12 threads. A second bootstrap with other code and another seed gives the same ratios, with interval ends within 0.00003. The wording of this result was fixed for every outcome before the Q4_0 run was evaluated.

| Model | PPL llama.cpp | PPL old engine | PPL fused | fused / llama.cpp [95 %] | within 0.995–1.005 | fused / old engine [95 %] |
|---|---:|---:|---:|---|---|---|
| Q8_0 | 17.1037 | 17.1026 | 17.1027 | 0.99994 [0.99936, 1.00050] | yes | 1.00001 [0.99936, 1.00060] |
| Q4_0 | 21.3755 | 21.3913 | 21.3853 | 1.00046 [0.99937, 1.00151] | yes | 0.99972 [0.99839, 1.00096] |

**What this means for the check as a whole: it stays not passed,** because gate G1 failed on 1.7B Q8_0 and the rule asked for both. The full text finds no loss: for both files the perplexity stays within 0.5 % of llama.cpp's with 95 % confidence.

**The user's decision (28 December): keep fused multiply-add,** with the failed gate and both full-text results in view. What follows from it:

- It comes from the branch `fast-math-fused` and goes into the engine version after M9's. M9's campaign belongs to the engine without it (891e21e). The engine with it was measured afterwards, in campaigns v4p and v4g: the README's table shows those speeds.
- Its speed is published only after a new campaign. That was campaign v4p, prompts only, on 29 December 2026: [RESULTS.md](RESULTS.md). The A/B on this page stays exploratory.
- Wherever its accuracy is reported, the failed gate G1 is reported with it.
- Merging is a separate step that still needs the user's yes.

## The laptop's results hold for the Pi

- The three ARM programs built for the A/B (before, fused, fused + `exp`) ran in QEMU as a Cortex-A76. For 0.6B Q8_0 and Q4_0 and two prompts (45 and 7 tokens), their logits, hidden states and greedy tokens are byte-identical to the x86 builds of the same commits.
- On real chunks, the one-token path and the batch path on 1 and 4 threads give the bytes of the 8-thread run, on all four models (one chunk each).
- 49 deliberate bugs, one at a time: all 23 in the fused steps and the model code were caught, and 25 of 26 in `vexp.rs` (18 before c5e10ff). The last one reorders an f64 sum, which practically never changes the f32 result.
