# M7 prefill: pinfer against llama.cpp, qwen3-0.6b-q8_0 pp512

Campaign `m7-prefill-06b`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270205.

| engine | T | n | median tok/s | IQR |
|---|---|---|---|---|
| llama-default | 1 | 3 | 58.58 | 58.58–58.60 |
| llama-default | 2 | 3 | 112.03 | 111.96–112.07 |
| llama-default | 3 | 3 | 155.19 | 155.01–155.24 |
| llama-default | 4 | 3 | 195.05 | 194.58–195.32 |
| llama-pthread | 1 | 3 | 58.58 | 58.57–58.61 |
| llama-pthread | 2 | 3 | 111.78 | 111.36–111.84 |
| llama-pthread | 3 | 3 | 154.63 | 154.54–154.82 |
| llama-pthread | 4 | 3 | 195.11 | 194.71–195.59 |
| pinfer | 1 | 3 | 42.90 | 42.89–42.92 |
| pinfer | 2 | 3 | 81.12 | 81.10–81.14 |
| pinfer | 3 | 3 | 111.38 | 111.33–111.50 |
| pinfer | 4 | 3 | 138.52 | 138.48–138.81 |

## pinfer over llama.cpp at the same T (ratio of medians, 95 % CI)

| T | llama-default | llama-pthread |
|---|---|---|
| 1 | 0.732 [0.732, 0.733] pinfer slower | 0.732 [0.731, 0.733] pinfer slower |
| 2 | 0.724 [0.723, 0.725] pinfer slower | 0.726 [0.725, 0.732] pinfer slower |
| 3 | 0.718 [0.717, 0.721] pinfer slower | 0.720 [0.718, 0.723] pinfer slower |
| 4 | 0.710 [0.708, 0.717] pinfer slower | 0.710 [0.706, 0.716] pinfer slower |

## Done test: pinfer over the faster llama.cpp build at T = 4 (target 0.6)

- pinfer T=4 138.52 tok/s over llama-pthread T=4 195.11 tok/s: ratio 0.710 (95 % CI 0.706–0.716) → **PASS**
- each at its best T: pinfer T=4 138.52 over llama-pthread T=4 195.11: ratio 0.710 (95 % CI 0.706–0.716) (≥ 0.6)

