# M6 Window A: m6-windowA.log

## GEMV, 151936 x 2048 (the output head), pinned, GB/s

| type | T | median GB/s | samples | valid |
|---|---|---|---|---|
| q4_0 | 1 | 11.05 | 5 | yes |
| q4_0 | 2 | 12.46 | 5 | yes |
| q4_0 | 3 | 11.63 | 5 | yes |
| q4_0 | 4 | 11.06 | 5 | yes |
| q8_0 | 1 | 13.30 | 5 | yes |
| q8_0 | 2 | 12.64 | 5 | yes |
| q8_0 | 3 | 11.99 | 5 | yes |
| q8_0 | 4 | 11.46 | 5 | yes |

## Q4_0 prefetch distance (PINFER_Q4_AHEAD, bytes), GB/s, no thermal readings in this sweep

| T | 0 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| 1 | 10.68 | 10.99 | 11.06 | 10.97 | 10.95 |
| 2 | 12.53 | 12.54 | 12.46 | 12.45 | 12.25 |

## Decode smoke, 1.7B Q4_0 tg64, tok/s (not greedy)

| T | fuse none | fuse all | all / none |
|---|---|---|---|
| 1 | 10.841 | 10.983 | 1.013 |
| 2 | 11.507 | 11.901 | 1.034 |
| 3 | 10.661 | 11.218 | 1.052 |
| 4 | 10.000 | 10.013 | 1.001 |

## Per-op profile (prof build, timers on), 1.7B Q4_0 tg64, greedy

| T | fuse | coverage | tok/s (timers on) | top ops (share of token time) |
|---|---|---|---|---|
| 1 | none | 99.8% | 10.81 | proj_up 20%, proj_gate 20%, proj_down 19%, head 17% |
| 1 | all | 99.8% | 10.88 | proj_gate_up 40%, proj_down 20%, head 18%, proj_qkv 13% |
| 2 | none | 99.8% | 11.45 | proj_gate 20%, proj_up 20%, proj_down 20%, head 16% |
| 2 | all | 99.8% | 11.95 | proj_gate_up 40%, proj_down 20%, head 17%, proj_qkv 14% |
| 3 | none | 99.8% | 10.92 | proj_gate 20%, proj_up 20%, proj_down 20%, head 17% |
| 3 | all | 99.8% | 10.56 | proj_gate_up 41%, proj_down 20%, head 17%, proj_qkv 13% |
| 4 | none | 99.8% | 9.93 | proj_gate 19%, proj_down 19%, proj_up 19%, head 16% |
| 4 | all | 99.9% | 10.44 | proj_gate_up 40%, proj_down 20%, head 16%, proj_qkv 14% |

## Fusion pre-screen, 1.7B Q4_0 tg64 greedy, T=2, ABBA (both passes pooled), vs fuse none

| fuse | n | median tok/s | ratio vs none [95 % CI] | claim |
|---|---|---|---|---|
| none | 10 | 11.164 | – | – |
| norm_quant | 10 | 11.276 | 1.010 [0.981, 1.041] | no detectable difference |
| qkv | 10 | 11.467 | 1.027 [0.990, 1.053] | no detectable difference |
| gate_up | 10 | 11.726 | 1.050 [1.007, 1.074] | gate_up faster |
| rope_kv | 10 | 11.305 | 1.013 [0.979, 1.035] | no detectable difference |
| head | 10 | 11.333 | 1.015 [0.979, 1.041] | no detectable difference |
| all | 10 | 11.869 | 1.063 [1.028, 1.097] | all faster |

Blocks outside the gate (temperature >= 75 C or a throttle bit): 0 of 48.
