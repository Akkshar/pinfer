# Why does llama.cpp read 8-bit prompts more slowly on four threads?

Exploratory. The plan and the predictions were written on 29 December 2026, before the test ran (commit 6aa1497). The short answer and the result were added afterwards. A [second test](#the-newest-version) on 30 December repeated it with the newest llama.cpp.

**Short answer:** its pieces of the matrices are too large for the caches. Cut into 16 pieces per thread instead of 4, the same prompt runs at 79.1 tok/s on four threads instead of 41.9.

## What happens

In [RESULTS.md](RESULTS.md) llama.cpp (b13385, both builds) reads a 512-token prompt with Qwen3-1.7B in Q8_0 at about 58 tok/s on three threads and 40 on four. The other three model files get faster from three to four threads, and so does pinfer with all four files.

## What the counters say

Medians of five valid runs from extra test G (`results-v3g-fa-pp512`): llama.cpp, pthread build, flash attention on. The counters cover the whole process: loading, a warm-up pass and the measured pass.

| Model | Threads | tok/s | Instructions (G) | Instructions per cycle | L2 refills (GB) | L3 refills (GB) |
|---|---|---|---|---|---|---|
| 1.7B Q8_0 | 3 | 59.7 | 237 | 1.82 | 17 | 91 |
| 1.7B Q8_0 | 4 | 42.5 | 244 | 1.05 | 92 | 221 |
| 1.7B Q4_0 | 3 | 73.8 | 210 | 2.08 | 13 | 16 |
| 1.7B Q4_0 | 4 | 92.1 | 210 | 1.98 | 12 | 17 |

The work stays the same, but the cores wait: more than twice as much data comes from outside the shared L3.

llama.cpp cuts each matrix into 4 pieces per thread (`ggml/src/ggml-cpu/repack.cpp`, `forward_mul_mat`), and a thread sweeps its whole piece again for every four prompt tokens. For the feed-forward matrices of the 1.7B model in Q8_0 (12.8 MiB each), a piece is 0.80 MiB on four threads. That is more than a core's own 512 KB of L2, and the pieces in use at the same time add up to 3.2 MiB, more than the shared 2 MB of L3. In Q4_0 a piece is 0.42 MiB.

One thing speaks against this simple story: on three threads the pieces are larger (1.06 MiB) and also add up to 3.2 MiB, and yet that case is fast.

## The test

One llama.cpp build with one changed line ([pi/llama-pieces.patch](../pi/llama-pieces.patch)) cuts the matrices into 4, 8 or 16 pieces per thread. 4 is upstream's value. The arithmetic doesn't change, only the order of the work. Spec: `campaigns/explore-llama-pieces.toml`, 1.7B, Q8_0 and Q4_0, three and four threads, three rounds, 36 runs. Evaluation: `harness/analysis/llama_pieces.py`.

| Pieces per thread | Size on 3 threads, Q8_0 | Size on 4 threads, Q8_0 |
|---|---|---|
| 4 (upstream) | 1.06 MiB | 0.80 MiB |
| 8 | 0.53 MiB | 0.40 MiB |
| 16 | 0.27 MiB | 0.20 MiB |

## Predictions

1. **It repeats:** with 4 pieces, Q8_0 on four threads reaches at most 0.80 of its speed on three. If not, the test says nothing.
2. **Smaller pieces remove the slowdown:** with 16 pieces, every Q8_0 run on four threads is faster than every run on three.
3. **The cache is the way it happens:** on four threads, 16 pieces at least halve the L3 refills of 4 pieces.
4. **Control:** in Q4_0 on four threads, whose pieces already fit in L2, 16 pieces change the speed by at most 5 %.

The explanation counts as supported only if all four hold. If 1 holds and 2 doesn't, it is wrong. Every other outcome is reported as it is. Each cell needs three valid runs.

These speeds don't go into any table of results, and llama.cpp's published speeds stay those of the unchanged version.

## Result

29 December 2026, 21:19 to 21:49 IST, 36 of 36 runs valid, the clock never throttled. Medians of three runs, counters as above.

| Model | Pieces | Threads | tok/s (each run) | Instructions per cycle | L2 refills (GB) | L3 refills (GB) |
|---|---|---|---|---|---|---|
| qwen3-1.7b-q8_0 | 4 | 3 | 59.5 (59.6, 59.5, 59.4) | 1.82 | 17 | 91 |
| qwen3-1.7b-q8_0 | 4 | 4 | 41.9 (42.2, 41.8, 41.9) | 1.02 | 94 | 225 |
| qwen3-1.7b-q8_0 | 8 | 3 | 61.7 (61.4, 61.7, 61.8) | 1.87 | 14 | 37 |
| qwen3-1.7b-q8_0 | 8 | 4 | 77.4 (77.0, 77.4, 77.4) | 1.76 | 16 | 53 |
| qwen3-1.7b-q8_0 | 16 | 3 | 62.4 (62.4, 62.4, 62.3) | 1.89 | 14 | 23 |
| qwen3-1.7b-q8_0 | 16 | 4 | 79.1 (79.1, 79.0, 79.1) | 1.79 | 17 | 23 |
| qwen3-1.7b-q4_0 | 4 | 3 | 74.4 (74.4, 74.5, 74.2) | 2.09 | 13 | 16 |
| qwen3-1.7b-q4_0 | 4 | 4 | 95.0 (94.9, 95.4, 95.0) | 1.99 | 12 | 17 |
| qwen3-1.7b-q4_0 | 8 | 3 | 74.2 (73.9, 74.2, 74.4) | 2.09 | 12 | 16 |
| qwen3-1.7b-q4_0 | 8 | 4 | 95.0 (95.0, 94.8, 95.3) | 1.98 | 13 | 16 |
| qwen3-1.7b-q4_0 | 16 | 3 | 74.4 (74.5, 74.4, 74.4) | 2.09 | 13 | 17 |
| qwen3-1.7b-q4_0 | 16 | 4 | 95.2 (95.2, 94.7, 95.2) | 1.98 | 13 | 17 |

- 1 it repeats: holds. 4 pieces, four threads / three: 0.705 (at most 0.80)
- 2 smaller pieces remove it: holds. 16 pieces: slowest on four 79.0, fastest on three 62.4 tok/s
- 3 through the cache: holds. L3 refills on four threads, 16 pieces / 4: 0.10 (at most 0.50)
- 4 the control stays: holds. Q4_0 on four threads, 16 pieces / 4: 1.002 (0.95 to 1.05)

All four hold, so the explanation counts as supported. 8 pieces already remove most of the slowdown.

**What it means for the comparison.** pinfer's lead over llama.cpp with this file compares pinfer on four threads with llama.cpp on three, because upstream's four pieces make four threads slower. With 16 pieces llama.cpp's best would be 79.1 tok/s instead of about 59.5. Against the 93.9 tok/s that pinfer reached in [campaign v4p](campaign-v4p.md), the lead would be about 1.19 instead of 1.57. For the older engine in the README's table it would be about 1.09 instead of 1.47. Both are rough figures, because the speeds come from different sessions. pinfer would still be ahead, but most of its lead comes from one constant in llama.cpp.

**What stays open.** On three threads the pieces are larger and still cost little: 16 pieces make three threads only 5 % faster. The test shows that the size of the pieces causes the slowdown on four threads, not why it sets in between three and four. It covers one model size, one prompt length, one llama.cpp version and one kind of processor.

**Notes on the run.** The kernel logged two lines during the runs, both saying that it lowered the highest sampling rate of `perf`. The build took 313 s (`llama-bench` sha256 `0819266c5afd016e…`). Data: `data/raw/explore-llama-pieces`. `pi/llama-pieces.sh` ended `launch` and `pull` with an error after their work was done, because it cleaned up its temporary folder too late; that was fixed after the run.

## The newest version

Exploratory. The plan and the predictions were written on 29 December 2026, before the test ran (commit 9f0b8b0). The result is below them.

All of the above is about b13385 of 16 December. In llama.cpp's newest version of 29 December (7bbd213072) the file that cuts the matrices is the same, byte for byte, but other parts have changed. So the same question again, on that version: 1.7B in Q8_0, three and four threads, three rounds, 18 runs. Spec: `campaigns/explore-llama-newest.toml`, evaluation: `harness/analysis/llama_newest.py`. Three variants: the unchanged version, and a build with the same patch set to 4 and to 16 pieces per thread.

1. **The newest version still has it:** unchanged, four threads reach at most 0.80 of the speed of three.
2. **The patch itself changes nothing:** set to 4 pieces, it is within 5 % of the unchanged version, on three and on four threads.
3. **Smaller pieces still remove it:** with 16 pieces, every run on four threads is faster than every run on three.
4. **Still through the cache:** on four threads, 16 pieces at least halve the L3 refills of 4 pieces.

If 1 fails, the newest version doesn't have the problem and there is nothing to report to llama.cpp. If 1 holds and any other fails, that is reported as it is. Each cell needs three valid runs.

### Result

30 December 2026, 22:20 to 22:45 IST, 18 of 18 runs valid, the clock never throttled, 73.3 °C at most. Medians of three runs.

| Variant | Threads | tok/s (each run) | L3 refills (GB) |
|---|---|---|---|
| unchanged | 3 | 59.4 (59.1, 59.4, 59.8) | 88 |
| unchanged | 4 | 42.2 (42.0, 42.2, 42.5) | 226 |
| patched, 4 pieces | 3 | 59.5 (59.4, 59.5, 59.9) | 92 |
| patched, 4 pieces | 4 | 43.1 (42.0, 43.1, 43.2) | 218 |
| patched, 16 pieces | 3 | 62.3 (62.3, 62.3, 62.5) | 23 |
| patched, 16 pieces | 4 | 79.3 (79.5, 79.3, 79.2) | 23 |

- 1 the newest version still has it: holds. Unchanged, four threads / three: 0.710 (at most 0.80)
- 2 the patch itself changes nothing: holds. 4 pieces / unchanged: 1.002 on three threads, 1.023 on four (0.95 to 1.05)
- 3 smaller pieces remove it: holds. 16 pieces: slowest on four 79.2, fastest on three 62.5 tok/s
- 4 through the cache: holds. L3 refills on four threads, 16 pieces / 4: 0.10 (at most 0.50)

All four hold. llama.cpp of 29 December slows down on four threads as b13385 does, and the same change of one constant removes it. This test covered neither Q4_0 nor 8 pieces, and it doesn't explain either why the slowdown sets in between three and four threads.

**Notes on the run.** The kernel logged two lines during the runs. The last two lines in its log afterwards both said that it lowered the highest sampling rate of `perf`. `llama-bench` sha256: unchanged `6b1af2696a9cd17d…`, patched `c3d9c1626b78b891…`. Data: `data/raw/explore-llama-newest`.
