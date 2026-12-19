# golden comparison (NMSE limit 1e-06)

ref `/home/akksh/pi-infer-work/fixtures/tiny-qwen3/golden`  vs  got `/home/akksh/pi-infer-work/m3-out/tiny-qwen3`

| prompt | tokens | logits NMSE max | top-1 mismatches | greedy | decode NMSE max | result |
|---|---:|---:|---:|---|---:|---|
| chat | 11 | 3.73e-13 | 0 | 16/16 identical | 4.50e-14 | pass |
| code | 9 | 4.34e-13 | 0 | 16/16 identical | 2.40e-14 | pass |
| cjk | 6 | 3.87e-13 | 0 | 16/16 identical | 3.74e-14 | pass |
| digits | 27 | 4.12e-13 | 0 | 16/16 identical | 4.23e-14 | pass |

Residual-stream NMSE per stage, worst over prompts:

| stage | NMSE |
|---|---:|
| embedding | 0.00e+00 |
| layer 1 | 1.59e-13 |
| layer 2 | 2.58e-13 |
| final norm | 2.50e-13 |

**PASS**
