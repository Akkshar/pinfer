# M7 prefill: pinfer against llama.cpp, qwen3-1.7b-q4_0 pp512

Campaign `m7-prefill`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270205.

| engine | T | n | median tok/s | IQR |
|---|---|---|---|---|
| llama-default | 1 | 5 | 27.00 | 26.98–27.00 |
| llama-default | 2 | 5 | 52.35 | 52.34–52.38 |
| llama-default | 3 | 5 | 74.37 | 74.33–74.45 |
| llama-default | 4 | 5 | 94.77 | 94.75–95.05 |
| llama-pthread | 1 | 5 | 26.98 | 26.98–26.98 |
| llama-pthread | 2 | 5 | 52.20 | 52.19–52.22 |
| llama-pthread | 3 | 5 | 74.21 | 74.20–74.35 |
| llama-pthread | 4 | 5 | 94.80 | 94.67–94.91 |
| pinfer | 1 | 5 | 19.98 | 19.97–19.99 |
| pinfer | 2 | 5 | 38.25 | 38.24–38.26 |
| pinfer | 3 | 5 | 53.74 | 53.73–53.75 |
| pinfer | 4 | 5 | 67.66 | 67.57–67.72 |

## pinfer over llama.cpp at the same T (ratio of medians, 95 % CI)

| T | llama-default | llama-pthread |
|---|---|---|
| 1 | 0.740 [0.739, 0.741] pinfer slower | 0.741 [0.739, 0.742] pinfer slower |
| 2 | 0.731 [0.729, 0.732] pinfer slower | 0.733 [0.732, 0.733] pinfer slower |
| 3 | 0.723 [0.722, 0.723] pinfer slower | 0.724 [0.722, 0.724] pinfer slower |
| 4 | 0.714 [0.702, 0.715] pinfer slower | 0.714 [0.701, 0.716] pinfer slower |

## Done test: pinfer over the faster llama.cpp build at T = 4 (target 0.6)

- pinfer T=4 67.66 tok/s over llama-pthread T=4 94.80 tok/s: ratio 0.714 (95 % CI 0.701–0.716) → **PASS**
- each at its best T: pinfer T=4 67.66 over llama-pthread T=4 94.80: ratio 0.714 (95 % CI 0.701–0.716) (≥ 0.6)

