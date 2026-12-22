# M7 prefill: pinfer against llama.cpp, qwen3-1.7b-q8_0 pp512

Campaign `m7-prefill`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270205.

| engine | T | n | median tok/s | IQR |
|---|---|---|---|---|
| llama-default | 1 | 5 | 21.81 | 21.81–21.82 |
| llama-default | 2 | 5 | 43.12 | 43.10–43.13 |
| llama-default | 3 | 5 | 59.62 | 59.58–59.67 |
| llama-default | 4 | 5 | 42.09 | 41.48–42.40 |
| llama-pthread | 1 | 5 | 21.82 | 21.82–21.82 |
| llama-pthread | 2 | 5 | 43.16 | 43.11–43.16 |
| llama-pthread | 3 | 5 | 59.80 | 59.73–59.81 |
| llama-pthread | 4 | 5 | 41.75 | 41.63–42.42 |
| pinfer | 1 | 5 | 20.98 | 20.97–20.98 |
| pinfer | 2 | 5 | 39.88 | 39.87–39.90 |
| pinfer | 3 | 5 | 56.61 | 56.58–56.63 |
| pinfer | 4 | 5 | 70.24 | 70.16–70.30 |

## pinfer over llama.cpp at the same T (ratio of medians, 95 % CI)

| T | llama-default | llama-pthread |
|---|---|---|
| 1 | 0.962 [0.960, 0.963] pinfer slower | 0.961 [0.960, 0.962] pinfer slower |
| 2 | 0.925 [0.923, 0.926] pinfer slower | 0.924 [0.923, 0.926] pinfer slower |
| 3 | 0.949 [0.948, 0.953] pinfer slower | 0.947 [0.946, 0.950] pinfer slower |
| 4 | 1.669 [1.621, 1.703] pinfer faster | 1.683 [1.641, 1.694] pinfer faster |

## Done test: pinfer over the faster llama.cpp build at T = 4 (target 0.6)

- pinfer T=4 70.24 tok/s over llama-default T=4 42.09 tok/s: ratio 1.669 (95 % CI 1.621–1.703) → **PASS**
- each at its best T: pinfer T=4 70.24 over llama-pthread T=3 59.80: ratio 1.175 (95 % CI 1.173–1.178) (≥ 0.6)

