# Why does llama.cpp read 8-bit prompts more slowly on four threads?

Exploratory. The first two parts and the predictions were written on 29 December 2026, before the test ran.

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
