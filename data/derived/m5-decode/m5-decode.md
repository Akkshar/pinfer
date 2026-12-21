# M5 decode: pinfer against llama.cpp, Qwen3-1.7B Q8_0 tg128

Campaign `m5-decode`, kind `results`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270129.

| engine | T | n | median | IQR | streamed GB/s | % of membw read |
|---|---|---|---|---|---|---|
| llama-default | 1 | 5/5 | 6.888 | 6.882–6.895 | 12.64 | 91 % |
| llama-default | 2 | 5/5 | 7.000 | 6.987–7.014 | 12.84 | 97 % |
| llama-default | 3 | 5/5 | 6.646 | 6.642–6.652 | 12.19 | 95 % |
| llama-default | 4 | 5/5 | 6.385 | 6.366–6.399 | 11.71 | 93 % |
| llama-pthread | 1 | 5/5 | 6.887 | 6.882–6.889 | 12.63 | 91 % |
| llama-pthread | 2 | 5/5 | 7.013 | 7.011–7.022 | 12.87 | 97 % |
| llama-pthread | 3 | 5/5 | 6.793 | 6.790–6.804 | 12.46 | 97 % |
| llama-pthread | 4 | 5/5 | 6.284 | 6.282–6.302 | 11.53 | 91 % |
| pinfer-gnu | 1 | 5/5 | 6.955 | 6.955–6.962 | 12.76 | 92 % |
| pinfer-gnu | 2 | 5/5 | 6.241 | 6.234–6.249 | 11.45 | 86 % |
| pinfer-gnu | 3 | 5/5 | 6.237 | 6.218–6.241 | 11.44 | 89 % |
| pinfer-gnu | 4 | 5/5 | 5.758 | 5.754–5.776 | 10.56 | 83 % |
| pinfer-musl | 1 | 5/5 | 6.915 | 6.912–6.924 | 12.68 | 92 % |
| pinfer-musl | 2 | 5/5 | 6.290 | 6.286–6.293 | 11.54 | 87 % |
| pinfer-musl | 3 | 5/5 | 6.188 | 6.166–6.205 | 11.35 | 89 % |
| pinfer-musl | 4 | 5/5 | 5.763 | 5.751–5.764 | 10.57 | 84 % |

Streamed bytes per token: 1.834 GB (file less token_embd).

## pinfer-musl against the others, same T (ratio of medians, 95 % CI)

| T | llama-default | llama-pthread | pinfer-gnu |
|---|---|---|---|
| 1 | 1.004 [1.002, 1.007] parity | 1.004 [1.002, 1.007] parity | 0.994 [0.992, 0.998] parity |
| 2 | 0.899 [0.896, 0.901] pinfer-musl slower | 0.897 [0.894, 0.899] pinfer-musl slower | 1.008 [1.005, 1.012] parity |
| 3 | 0.931 [0.924, 0.935] pinfer-musl slower | 0.911 [0.904, 0.914] pinfer-musl slower | 0.992 [0.985, 0.998] parity |
| 4 | 0.903 [0.898, 0.906] pinfer-musl slower | 0.917 [0.912, 0.923] pinfer-musl slower | 1.001 [0.994, 1.005] parity |

## membw read (GB/s, largest size, median)

| T | GB/s |
|---|---|
| 1 | 13.85 |
| 2 | 13.26 |
| 3 | 12.80 |
| 4 | 12.66 |

## Q8_0 GEMV, 151936 x 2048 (the 1.7B output head), pinned

| T | GB/s | % of membw read |
|---|---|---|
| 1 | 13.32 | 96 % |
| 2 | 12.76 | 96 % |
| 3 | 11.99 | 94 % |
| 4 | 11.44 | 90 % |

## Done test (interim, PLAN.md §6, W7)

- pinfer best: pinfer-musl T=1 at 6.915 tok/s
- llama.cpp best: llama-pthread T=2 at 7.013 tok/s
- ratio 0.986 (95 % CI 0.983–0.989) against the target 0.7 → **PASS**
