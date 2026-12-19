# golden comparison (NMSE limit 1e-06)

ref `/home/akksh/pi-infer-work/fixtures/smollm2-135m-q8_0/golden`  vs  got `/home/akksh/pi-infer-work/m3-out/smollm2-135m-q8_0`

| prompt | tokens | logits NMSE max | top-1 mismatches | greedy | decode NMSE max | result |
|---|---:|---:|---:|---|---:|---|
| prose | 9 | 1.64e-10 | 0 | 32/32 identical | 5.27e-13 | pass |
| code | 24 | 1.42e-11 | 0 | 32/32 identical | 1.82e-13 | pass |
| digits | 41 | 1.00e-11 | 0 | 32/32 identical | 4.01e-13 | pass |
| question | 12 | 5.22e-11 | 0 | 32/32 identical | 1.98e-12 | pass |

Residual-stream NMSE per stage, worst over prompts:

| stage | NMSE |
|---|---:|
| embedding | 0.00e+00 |
| layer 1 | 1.82e-13 |
| layer 2 | 2.24e-13 |
| layer 3 | 5.19e-13 |
| layer 4 | 5.21e-13 |
| layer 5 | 5.24e-13 |
| layer 6 | 5.32e-13 |
| layer 7 | 5.36e-13 |
| layer 8 | 5.46e-13 |
| layer 9 | 6.33e-13 |
| layer 10 | 1.28e-12 |
| layer 11 | 3.17e-12 |
| layer 12 | 3.68e-13 |
| layer 13 | 3.68e-13 |
| layer 14 | 3.69e-13 |
| layer 15 | 3.69e-13 |
| layer 16 | 3.70e-13 |
| layer 17 | 3.70e-13 |
| layer 18 | 3.71e-13 |
| layer 19 | 3.71e-13 |
| layer 20 | 3.71e-13 |
| layer 21 | 3.71e-13 |
| layer 22 | 3.71e-13 |
| layer 23 | 3.71e-13 |
| layer 24 | 3.71e-13 |
| layer 25 | 3.72e-13 |
| layer 26 | 3.72e-13 |
| layer 27 | 3.72e-13 |
| layer 28 | 3.76e-13 |
| layer 29 | 1.07e-11 |
| layer 30 | 2.95e-12 |
| final norm | 6.22e-12 |

**PASS**
