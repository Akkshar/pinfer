# M6 decode: pinfer against llama.cpp, qwen3-1.7b-q4_0 tg128

Campaign `m6-decode`, kind `results`; valid runs only, median and IQR of tok/s. Bootstrap: 10,000 resamples, seed 20270205.

| engine | T | n | median tok/s | IQR | streamed GB/s | % of membw read |
|---|---|---|---|---|---|---|
| llama-default | 1 | 5 | 11.109 | 11.101–11.113 | 10.82 | 78 % |
| llama-default | 2 | 5 | 12.884 | 12.847–12.885 | 12.55 | 95 % |
| llama-default | 3 | 5 | 12.346 | 12.315–12.371 | 12.03 | 94 % |
| llama-default | 4 | 5 | 11.655 | 11.647–11.667 | 11.35 | 89 % |
| llama-pthread | 1 | 5 | 11.109 | 11.096–11.114 | 10.82 | 78 % |
| llama-pthread | 2 | 5 | 12.940 | 12.896–12.944 | 12.61 | 95 % |
| llama-pthread | 3 | 5 | 12.432 | 12.409–12.452 | 12.11 | 95 % |
| llama-pthread | 4 | 5 | 11.782 | 11.781–11.801 | 11.48 | 90 % |
| pinfer | 1 | 5 | 10.762 | 10.759–10.765 | 10.48 | 76 % |
| pinfer | 2 | 5 | 11.658 | 11.648–11.663 | 11.36 | 86 % |
| pinfer | 3 | 5 | 10.987 | 10.986–10.999 | 10.70 | 84 % |
| pinfer | 4 | 5 | 10.194 | 10.179–10.198 | 9.93 | 78 % |
| pinfer-greedy | 1 | 5 | 10.758 | 10.751–10.760 | 10.48 | 76 % |
| pinfer-greedy | 2 | 5 | 11.765 | 11.740–11.796 | 11.46 | 87 % |
| pinfer-greedy | 3 | 5 | 11.057 | 11.050–11.082 | 10.77 | 84 % |
| pinfer-greedy | 4 | 5 | 10.230 | 10.222–10.244 | 9.97 | 78 % |

Streamed bytes per token: 0.974 GB (file less token_embd).

## pinfer against llama.cpp at the same T (ratio of medians, 95 % CI)

| engine | T | llama-default | llama-pthread |
|---|---|---|---|
| pinfer | 1 | 0.969 [0.968, 0.971] pinfer slower | 0.969 [0.968, 0.973] pinfer slower |
| pinfer | 2 | 0.905 [0.902, 0.909] pinfer slower | 0.901 [0.899, 0.908] pinfer slower |
| pinfer | 3 | 0.890 [0.886, 0.893] pinfer slower | 0.884 [0.882, 0.894] pinfer slower |
| pinfer | 4 | 0.875 [0.871, 0.923] pinfer slower | 0.865 [0.861, 0.866] pinfer slower |
| pinfer-greedy | 1 | 0.968 [0.967, 0.970] pinfer-greedy slower | 0.968 [0.967, 0.973] pinfer-greedy slower |
| pinfer-greedy | 2 | 0.913 [0.910, 0.918] pinfer-greedy slower | 0.909 [0.906, 0.916] pinfer-greedy slower |
| pinfer-greedy | 3 | 0.896 [0.868, 0.900] pinfer-greedy slower | 0.889 [0.862, 0.900] pinfer-greedy slower |
| pinfer-greedy | 4 | 0.878 [0.875, 0.926] pinfer-greedy slower | 0.868 [0.865, 0.870] pinfer-greedy slower |

## membw read (GB/s, largest size, median)

| T | GB/s |
|---|---|
| 1 | 13.85 |
| 2 | 13.25 |
| 3 | 12.78 |
| 4 | 12.70 |

## Done test: best pinfer / best llama.cpp, each at its best T (target 0.8)

- pinfer T=2 11.658 tok/s over llama-pthread T=2 12.940 tok/s: ratio 0.901 (95 % CI 0.899–0.908) → **PASS**
- pinfer-greedy T=2 11.765 tok/s over llama-pthread T=2 12.940 tok/s: ratio 0.909 (95 % CI 0.906–0.916) → **PASS**
