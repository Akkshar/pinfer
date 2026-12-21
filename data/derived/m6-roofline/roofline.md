# M6 decode roofline

membw read (GB/s): T=1: 13.85, T=2: 13.25, T=3: 12.78, T=4: 12.70
peak sdot: 153.5 GOP/s per core

### tg64, T=1, fuse `all`: 64 tokens, 91.87 ms/token (10.88 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate_up | 40.2 | 36935 | 396.36 | 10.73 | 77 | 38.2 | 25 | memory |
| proj_down | 19.5 | 17916 | 198.18 | 11.06 | 80 | 39.3 | 26 | memory |
| head | 17.6 | 16174 | 175.03 | 10.82 | 78 | 38.5 | 25 | memory |
| proj_qkv | 13.1 | 12047 | 132.12 | 10.97 | 79 | 39.0 | 25 | memory |
| proj_o | 6.8 | 6228 | 66.06 | 10.61 | 77 | 37.7 | 25 | memory |
| attention | 1.9 | 1770 | 3.73 | 2.11 | 15 | 4.2 | 3 | overhead |
| qk_norm_rope_kv | 0.3 | 294 | 0.57 | 1.95 | 14 | 1.8 | 1 | overhead |
| attn_norm | 0.2 | 148 | 0.69 | 4.66 | 34 | 1.6 | 1 | overhead |
| ffn_norm | 0.2 | 142 | 0.69 | 4.83 | 35 | 1.6 | 1 | overhead |
| residual_ffn | 0.0 | 26 | 0.69 | 26.50 | 191 | 2.2 | 1 | memory |
| residual_attn | 0.0 | 24 | 0.69 | 28.56 | 206 | 2.4 | 2 | memory |
| embed | 0.0 | 18 | 0.00 | 0.06 | 0 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 3 | 0.02 | 7.05 | 51 | 2.3 | 2 | memory |

Matrix products together: 97.2 % of the token, 10.84 GB/s = 78 % of membw read at T=1 (13.85 GB/s); everything else 2.8 %.
Per-layer `proj_gate_up` time: min 0.99x, max 1.01x of the mean.

### tg64, T=1, fuse `none`: 64 tokens, 92.12 ms/token (10.86 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_up | 19.6 | 18061 | 198.18 | 10.97 | 79 | 39.0 | 25 | memory |
| proj_gate | 19.6 | 18043 | 198.18 | 10.98 | 79 | 39.1 | 25 | memory |
| proj_down | 19.5 | 17960 | 198.18 | 11.03 | 80 | 39.2 | 26 | memory |
| head | 17.4 | 16009 | 175.03 | 10.93 | 79 | 38.9 | 25 | memory |
| proj_q | 6.6 | 6102 | 66.06 | 10.83 | 78 | 38.5 | 25 | memory |
| proj_o | 6.6 | 6071 | 66.06 | 10.88 | 79 | 38.7 | 25 | memory |
| proj_k | 3.3 | 3072 | 33.03 | 10.75 | 78 | 38.2 | 25 | memory |
| proj_v | 3.3 | 3069 | 33.03 | 10.76 | 78 | 38.3 | 25 | memory |
| attention | 1.9 | 1744 | 3.73 | 2.14 | 15 | 4.3 | 3 | overhead |
| silu_mul | 1.4 | 1248 | 2.06 | 1.65 | 12 | 0.7 | 0 | overhead |
| qk_norm_rope_kv | 0.3 | 291 | 0.57 | 1.97 | 14 | 1.8 | 1 | overhead |
| attn_norm | 0.1 | 88 | 0.69 | 7.84 | 57 | 2.6 | 2 | memory |
| ffn_norm | 0.1 | 81 | 0.69 | 8.45 | 61 | 2.8 | 2 | memory |
| residual_ffn | 0.0 | 35 | 0.69 | 19.88 | 144 | 1.7 | 1 | memory |
| residual_attn | 0.0 | 29 | 0.69 | 23.39 | 169 | 1.9 | 1 | memory |
| embed | 0.0 | 16 | 0.00 | 0.07 | 1 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 4 | 0.02 | 6.80 | 49 | 2.3 | 1 | overhead |

Matrix products together: 96.0 % of the token, 10.95 GB/s = 79 % of membw read at T=1 (13.85 GB/s); everything else 4.0 %.
Per-layer `proj_up` time: min 0.99x, max 1.01x of the mean.

### tg64, T=2, fuse `all`: 64 tokens, 83.65 ms/token (11.95 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate_up | 39.7 | 33174 | 396.36 | 11.95 | 90 | 42.5 | 14 | memory |
| proj_down | 19.8 | 16562 | 198.18 | 11.97 | 90 | 42.5 | 14 | memory |
| head | 16.6 | 13901 | 175.03 | 12.59 | 95 | 44.8 | 15 | memory |
| proj_qkv | 13.7 | 11429 | 132.12 | 11.56 | 87 | 41.1 | 13 | memory |
| proj_o | 7.2 | 6019 | 66.06 | 10.98 | 83 | 39.0 | 13 | memory |
| attention | 2.1 | 1743 | 3.73 | 2.14 | 16 | 4.3 | 1 | overhead |
| qk_norm_rope_kv | 0.3 | 288 | 0.57 | 1.99 | 15 | 1.8 | 1 | overhead |
| attn_norm | 0.2 | 146 | 0.69 | 4.73 | 36 | 1.6 | 1 | overhead |
| ffn_norm | 0.2 | 143 | 0.69 | 4.80 | 36 | 1.6 | 1 | overhead |
| residual_ffn | 0.0 | 35 | 0.69 | 19.58 | 148 | 1.6 | 1 | memory |
| residual_attn | 0.0 | 29 | 0.69 | 23.91 | 180 | 2.0 | 1 | memory |
| embed | 0.0 | 19 | 0.00 | 0.06 | 0 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 4 | 0.02 | 6.91 | 52 | 2.3 | 1 | memory |

Matrix products together: 96.9 % of the token, 11.93 GB/s = 90 % of membw read at T=2 (13.25 GB/s); everything else 3.1 %.
Per-layer `proj_gate_up` time: min 0.97x, max 1.02x of the mean.

### tg64, T=2, fuse `none`: 64 tokens, 87.00 ms/token (11.49 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate | 19.6 | 17045 | 198.18 | 11.63 | 88 | 41.3 | 13 | memory |
| proj_up | 19.6 | 17017 | 198.18 | 11.65 | 88 | 41.4 | 13 | memory |
| proj_down | 19.5 | 16981 | 198.18 | 11.67 | 88 | 41.5 | 14 | memory |
| head | 16.5 | 14312 | 175.03 | 12.23 | 92 | 43.5 | 14 | memory |
| proj_o | 6.9 | 6000 | 66.06 | 11.01 | 83 | 39.1 | 13 | memory |
| proj_q | 6.8 | 5940 | 66.06 | 11.12 | 84 | 39.5 | 13 | memory |
| proj_k | 3.4 | 2999 | 33.03 | 11.01 | 83 | 39.2 | 13 | memory |
| proj_v | 3.4 | 2980 | 33.03 | 11.09 | 84 | 39.4 | 13 | memory |
| attention | 2.0 | 1764 | 3.73 | 2.11 | 16 | 4.2 | 1 | overhead |
| silu_mul | 1.4 | 1252 | 2.06 | 1.65 | 12 | 0.7 | 0 | overhead |
| qk_norm_rope_kv | 0.3 | 287 | 0.57 | 2.00 | 15 | 1.8 | 1 | overhead |
| attn_norm | 0.1 | 87 | 0.69 | 7.90 | 60 | 2.6 | 1 | memory |
| ffn_norm | 0.1 | 82 | 0.69 | 8.35 | 63 | 2.8 | 1 | memory |
| residual_ffn | 0.0 | 33 | 0.69 | 20.74 | 157 | 1.7 | 1 | memory |
| residual_attn | 0.0 | 32 | 0.69 | 21.43 | 162 | 1.8 | 1 | memory |
| embed | 0.0 | 17 | 0.00 | 0.07 | 1 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 4 | 0.02 | 6.88 | 52 | 2.3 | 1 | memory |

Matrix products together: 95.7 % of the token, 11.62 GB/s = 88 % of membw read at T=2 (13.25 GB/s); everything else 4.3 %.
Per-layer `proj_gate` time: min 0.97x, max 1.04x of the mean.

### tg64, T=3, fuse `all`: 64 tokens, 94.65 ms/token (10.57 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate_up | 40.8 | 38616 | 396.36 | 10.26 | 80 | 36.5 | 8 | memory |
| proj_down | 20.2 | 19163 | 198.18 | 10.34 | 81 | 36.8 | 8 | memory |
| head | 16.9 | 15956 | 175.03 | 10.97 | 86 | 39.0 | 8 | memory |
| proj_qkv | 12.7 | 12018 | 132.12 | 10.99 | 86 | 39.1 | 8 | memory |
| proj_o | 6.6 | 6243 | 66.06 | 10.58 | 83 | 37.6 | 8 | memory |
| attention | 1.9 | 1801 | 3.73 | 2.07 | 16 | 4.1 | 1 | overhead |
| qk_norm_rope_kv | 0.3 | 298 | 0.57 | 1.92 | 15 | 1.7 | 0 | overhead |
| attn_norm | 0.2 | 145 | 0.69 | 4.76 | 37 | 1.6 | 0 | overhead |
| ffn_norm | 0.2 | 144 | 0.69 | 4.79 | 38 | 1.6 | 0 | overhead |
| residual_ffn | 0.1 | 48 | 0.69 | 14.21 | 111 | 1.2 | 0 | memory |
| residual_attn | 0.0 | 41 | 0.69 | 16.97 | 133 | 1.4 | 0 | memory |
| embed | 0.0 | 20 | 0.00 | 0.06 | 0 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 4 | 0.02 | 6.97 | 55 | 2.3 | 1 | memory |

Matrix products together: 97.2 % of the token, 10.52 GB/s = 82 % of membw read at T=3 (12.78 GB/s); everything else 2.8 %.
Per-layer `proj_gate_up` time: min 0.98x, max 1.02x of the mean.

### tg64, T=3, fuse `none`: 64 tokens, 91.18 ms/token (10.97 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate | 20.4 | 18557 | 198.18 | 10.68 | 84 | 38.0 | 8 | memory |
| proj_up | 20.3 | 18473 | 198.18 | 10.73 | 84 | 38.1 | 8 | memory |
| proj_down | 19.9 | 18152 | 198.18 | 10.92 | 85 | 38.8 | 8 | memory |
| head | 16.8 | 15326 | 175.03 | 11.42 | 89 | 40.6 | 9 | memory |
| proj_o | 6.2 | 5636 | 66.06 | 11.72 | 92 | 41.7 | 9 | memory |
| proj_q | 6.2 | 5633 | 66.06 | 11.73 | 92 | 41.7 | 9 | memory |
| proj_k | 3.1 | 2824 | 33.03 | 11.70 | 92 | 41.6 | 9 | memory |
| proj_v | 3.1 | 2797 | 33.03 | 11.81 | 92 | 42.0 | 9 | memory |
| attention | 1.9 | 1767 | 3.73 | 2.11 | 17 | 4.2 | 1 | overhead |
| silu_mul | 1.4 | 1288 | 2.06 | 1.60 | 13 | 0.7 | 0 | overhead |
| qk_norm_rope_kv | 0.3 | 290 | 0.57 | 1.97 | 15 | 1.8 | 0 | overhead |
| attn_norm | 0.1 | 87 | 0.69 | 7.87 | 62 | 2.6 | 1 | memory |
| ffn_norm | 0.1 | 84 | 0.69 | 8.21 | 64 | 2.7 | 1 | memory |
| residual_ffn | 0.1 | 47 | 0.69 | 14.76 | 115 | 1.2 | 0 | memory |
| residual_attn | 0.0 | 41 | 0.69 | 16.64 | 130 | 1.4 | 0 | memory |
| embed | 0.0 | 17 | 0.00 | 0.07 | 1 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 4 | 0.02 | 6.81 | 53 | 2.3 | 0 | memory |

Matrix products together: 95.9 % of the token, 11.07 GB/s = 87 % of membw read at T=3 (12.78 GB/s); everything else 4.1 %.
Per-layer `proj_gate` time: min 0.97x, max 1.03x of the mean.

### tg64, T=4, fuse `all`: 64 tokens, 95.77 ms/token (10.44 tok/s with the timers on); coverage 99.9 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate_up | 39.6 | 37906 | 396.36 | 10.46 | 82 | 37.2 | 6 | memory |
| proj_down | 19.6 | 18731 | 198.18 | 10.58 | 83 | 37.6 | 6 | memory |
| head | 16.4 | 15716 | 175.03 | 11.14 | 88 | 39.6 | 6 | memory |
| proj_qkv | 14.0 | 13376 | 132.12 | 9.88 | 78 | 35.1 | 6 | memory |
| proj_o | 7.7 | 7408 | 66.06 | 8.92 | 70 | 31.7 | 5 | memory |
| attention | 1.9 | 1800 | 3.73 | 2.07 | 16 | 4.1 | 1 | overhead |
| qk_norm_rope_kv | 0.3 | 292 | 0.57 | 1.97 | 15 | 1.8 | 0 | overhead |
| ffn_norm | 0.2 | 145 | 0.69 | 4.74 | 37 | 1.6 | 0 | overhead |
| attn_norm | 0.2 | 144 | 0.69 | 4.77 | 38 | 1.6 | 0 | overhead |
| residual_ffn | 0.0 | 46 | 0.69 | 15.02 | 118 | 1.3 | 0 | memory |
| residual_attn | 0.0 | 42 | 0.69 | 16.47 | 130 | 1.4 | 0 | memory |
| embed | 0.0 | 20 | 0.00 | 0.06 | 0 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 3 | 0.02 | 7.03 | 55 | 2.3 | 0 | memory |

Matrix products together: 97.3 % of the token, 10.39 GB/s = 82 % of membw read at T=4 (12.70 GB/s); everything else 2.7 %.
Per-layer `proj_gate_up` time: min 0.98x, max 1.02x of the mean.

### tg64, T=4, fuse `none`: 64 tokens, 100.28 ms/token (9.97 tok/s with the timers on); coverage 99.8 %

| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |
|---|---|---|---|---|---|---|---|---|
| proj_gate | 19.1 | 19160 | 198.18 | 10.34 | 81 | 36.8 | 6 | memory |
| proj_down | 19.1 | 19157 | 198.18 | 10.34 | 81 | 36.8 | 6 | memory |
| proj_up | 19.1 | 19145 | 198.18 | 10.35 | 82 | 36.8 | 6 | memory |
| head | 16.1 | 16158 | 175.03 | 10.83 | 85 | 38.5 | 6 | memory |
| proj_o | 7.4 | 7435 | 66.06 | 8.89 | 70 | 31.6 | 5 | memory |
| proj_q | 7.2 | 7171 | 66.06 | 9.21 | 73 | 32.8 | 5 | memory |
| proj_k | 4.1 | 4121 | 33.03 | 8.01 | 63 | 28.5 | 5 | memory |
| proj_v | 4.1 | 4093 | 33.03 | 8.07 | 64 | 28.7 | 5 | memory |
| attention | 1.8 | 1782 | 3.73 | 2.09 | 16 | 4.2 | 1 | overhead |
| silu_mul | 1.3 | 1304 | 2.06 | 1.58 | 12 | 0.7 | 0 | overhead |
| qk_norm_rope_kv | 0.3 | 299 | 0.57 | 1.92 | 15 | 1.7 | 0 | overhead |
| attn_norm | 0.1 | 88 | 0.69 | 7.79 | 61 | 2.6 | 0 | memory |
| ffn_norm | 0.1 | 86 | 0.69 | 7.99 | 63 | 2.7 | 0 | memory |
| residual_ffn | 0.0 | 48 | 0.69 | 14.48 | 114 | 1.2 | 0 | memory |
| residual_attn | 0.0 | 42 | 0.69 | 16.23 | 128 | 1.4 | 0 | memory |
| embed | 0.0 | 18 | 0.00 | 0.06 | 1 | 0.1 | 0 | overhead |
| final_norm | 0.0 | 3 | 0.02 | 7.14 | 56 | 2.4 | 0 | memory |

Matrix products together: 96.2 % of the token, 10.03 GB/s = 79 % of membw read at T=4 (12.70 GB/s); everything else 3.8 %.
Per-layer `proj_gate` time: min 0.98x, max 1.02x of the mean.

Lowest coverage: 99.8 % (needs >= 95 %).
