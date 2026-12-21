# M6 decode: pinfer against llama.cpp, qwen3-0.6b-q4_0 tg128

Campaign `m6-decode-06b`, kind `results`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270205.

| engine | T | n | median tok/s | IQR | streamed GB/s | % of membw read |
|---|---|---|---|---|---|---|
| llama-default | 1 | 5 | 28.063 | 28.032–28.103 | 9.58 | – |
| llama-default | 2 | 5 | 33.321 | 33.289–33.345 | 11.38 | – |
| llama-default | 3 | 5 | 31.943 | 31.937–31.957 | 10.91 | – |
| llama-default | 4 | 5 | 32.460 | 32.418–32.465 | 11.08 | – |
| llama-pthread | 1 | 5 | 28.072 | 28.018–28.115 | 9.59 | – |
| llama-pthread | 2 | 5 | 33.442 | 33.422–33.459 | 11.42 | – |
| llama-pthread | 3 | 5 | 31.965 | 31.937–31.986 | 10.91 | – |
| llama-pthread | 4 | 5 | 32.830 | 32.818–32.902 | 11.21 | – |
| pinfer | 1 | 5 | 27.846 | 27.820–27.868 | 9.51 | – |
| pinfer | 2 | 5 | 30.268 | 30.225–30.377 | 10.34 | – |
| pinfer | 3 | 5 | 28.618 | 28.557–28.679 | 9.77 | – |
| pinfer | 4 | 5 | 25.478 | 25.449–25.494 | 8.70 | – |

Streamed bytes per token: 0.341 GB (file less token_embd).

## pinfer against llama.cpp at the same T (ratio of medians, 95 % CI)

| engine | T | llama-default | llama-pthread |
|---|---|---|---|
| pinfer | 1 | 0.992 [0.989, 0.995] parity | 0.992 [0.989, 0.995] parity |
| pinfer | 2 | 0.908 [0.903, 0.913] pinfer slower | 0.905 [0.900, 0.909] pinfer slower |
| pinfer | 3 | 0.896 [0.893, 0.899] pinfer slower | 0.895 [0.892, 0.901] pinfer slower |
| pinfer | 4 | 0.785 [0.781, 0.790] pinfer slower | 0.776 [0.772, 0.779] pinfer slower |

## Done test: best pinfer / best llama.cpp, each at its best T (target 0.8)

- pinfer T=2 30.268 tok/s over llama-pthread T=2 33.442 tok/s: ratio 0.905 (95 % CI 0.900–0.909) → **PASS**
- pinfer-greedy: no valid runs
