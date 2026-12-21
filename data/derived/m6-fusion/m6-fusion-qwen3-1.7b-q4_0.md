# M6 fusion A/B: qwen3-1.7b-q4_0 tg128 (base `fuse-none`)

Campaign `m6-fusion`; interleaved runs, valid only. Ratio of medians against the base with a 10,000-resample bootstrap 95 % CI (seed 20270205). A fusion that does not show 'faster' stays off.

| variant | T | n | median tok/s | IQR | ratio vs base | 95 % CI | verdict |
|---|---|---|---|---|---|---|---|
| fuse-none | 2 | 10 | 11.123 | 11.116–11.147 | 1 (base) | – | – |
| fuse-all | 2 | 10 | 11.763 | 11.756–11.788 | 1.058 | [1.055, 1.060] | fuse-all faster |
| fuse-gate_up | 2 | 10 | 11.556 | 11.536–11.575 | 1.039 | [1.035, 1.041] | fuse-gate_up faster |
| fuse-head | 2 | 10 | 11.281 | 11.239–11.304 | 1.014 | [1.009, 1.017] | parity |
| fuse-norm_quant | 2 | 10 | 11.190 | 11.178–11.220 | 1.006 | [1.003, 1.009] | parity |
| fuse-qkv | 2 | 10 | 11.071 | 11.061–11.084 | 0.995 | [0.992, 0.997] | parity |
| fuse-rope_kv | 2 | 10 | 11.130 | 11.117–11.144 | 1.001 | [0.998, 1.003] | parity |
| legacy-m5 | 2 | 10 | 11.243 | 11.230–11.252 | 1.011 | [1.008, 1.012] | parity |
