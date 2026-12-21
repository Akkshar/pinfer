# M6 Q8_0 regression check: qwen3-1.7b-q8_0 tg128

Campaign `m6-q8` against M5's `m5-decode`; valid runs only, median of tok/s. Each M6 engine is compared with M5's `pinfer-musl` (the same build and libc) at the same T; a regression is a ratio of medians whose 95 % CI is below 1.0 and at least 3 % down (10,000 resamples, seed 20270205). T=1 is the done-test gate.

| engine | T | n | median tok/s | IQR | streamed GB/s | % of membw read |
|---|---|---|---|---|---|---|
| pinfer-q8 | 1 | 5 | 7.016 | 7.007–7.017 | 12.87 | – |
| pinfer-q8 | 2 | 5 | 6.383 | 6.336–6.399 | 11.71 | – |
| pinfer-q8 | 3 | 5 | 6.117 | 6.115–6.145 | 11.22 | – |
| pinfer-q8 | 4 | 5 | 5.749 | 5.743–5.751 | 10.55 | – |

## Against M5's `pinfer-musl`, same T (ratio of medians, 95 % CI)

| engine | T | M6 tok/s | M5 tok/s | ratio [95 % CI] | claim |
|---|---|---|---|---|---|
| pinfer-q8 | 1 | 7.016 | 6.915 | 1.015 [1.010, 1.015] | parity |
| pinfer-q8 | 2 | 6.383 | 6.290 | 1.015 [1.005, 1.026] | parity |
| pinfer-q8 | 3 | 6.117 | 6.188 | 0.989 [0.985, 1.000] | parity |
| pinfer-q8 | 4 | 5.749 | 5.763 | 0.998 [0.995, 1.001] | parity |

## Done test: no regression at T=1

- pinfer-q8 T=1: 7.016 tok/s against M5 `pinfer-musl` 6.915 (n=5 valid runs): ratio 1.015, 95 % CI 1.010–1.015, parity → **PASS**

For reference, M5's T=1 medians are `pinfer-musl` 6.915 tok/s (5 valid runs); `pinfer-gnu` 6.955 tok/s (5 valid runs). The brief's 6.96 tok/s is the glibc (`pinfer-gnu`) one; the musl build is compared with M5's musl and a glibc build with M5's glibc, so no other pairing gives a verdict here.
