# M7 prefill: pinfer against llama.cpp, qwen3-0.6b-q4_0 pp512

Campaign `m7-prefill-06b`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270205.

| engine | T | n | median tok/s | IQR |
|---|---|---|---|---|
| llama-default | 1 | 3 | 67.89 | 67.89–67.97 |
| llama-default | 2 | 3 | 128.54 | 128.53–128.54 |
| llama-default | 3 | 3 | 177.85 | 177.81–178.11 |
| llama-default | 4 | 3 | 223.51 | 223.37–224.29 |
| llama-pthread | 1 | 3 | 67.88 | 67.85–67.89 |
| llama-pthread | 2 | 3 | 128.38 | 128.38–128.70 |
| llama-pthread | 3 | 3 | 177.29 | 177.18–177.50 |
| llama-pthread | 4 | 3 | 224.33 | 223.52–225.06 |
| pinfer | 1 | 3 | 42.00 | 41.97–42.00 |
| pinfer | 2 | 3 | 79.10 | 78.99–79.21 |
| pinfer | 3 | 3 | 108.71 | 108.61–108.84 |
| pinfer | 4 | 3 | 134.36 | 134.17–134.59 |

## pinfer over llama.cpp at the same T (ratio of medians, 95 % CI)

| T | llama-default | llama-pthread |
|---|---|---|
| 1 | 0.619 [0.616, 0.619] pinfer slower | 0.619 [0.618, 0.619] pinfer slower |
| 2 | 0.615 [0.614, 0.617] pinfer slower | 0.616 [0.611, 0.618] pinfer slower |
| 3 | 0.611 [0.608, 0.613] pinfer slower | 0.613 [0.611, 0.615] pinfer slower |
| 4 | 0.601 [0.595, 0.604] pinfer slower | 0.599 [0.593, 0.605] pinfer slower |

## Done test: pinfer over the faster llama.cpp build at T = 4 (target 0.6)

- pinfer T=4 134.36 tok/s over llama-pthread T=4 224.33 tok/s: ratio 0.599 (95 % CI 0.593–0.605) → **FAIL**
- each at its best T: pinfer T=4 134.36 over llama-pthread T=4 224.33: ratio 0.599 (95 % CI 0.593–0.605) (< 0.6)

