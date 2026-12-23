# M8 results: perplexity and KLD against llama.cpp

**D3 passes for both files (2026-12-23).** On wikitext-2, pinfer's perplexity is within 0.5 % of llama.cpp's for Q8_0 and Q4_0, and both confidence intervals contain 1.

Raspberry Pi 5 (4x A76, 8 GB), kernel `6.12.105-lab+`, benchmode on. Qwen3-1.7B Q8_0 and Q4_0, the same GGUF files in both engines. pinfer from commit `e69ffaf` (`aarch64-unknown-linux-musl`, `target-cpu=cortex-a76`), llama.cpp b13385. Method and frozen rules: `docs/METHOD.md` §6. Generated tables: `data/derived/m8-quality/quality.md`. Raw data: `data/raw/m8-quality/{q4_0,q8_0}/`.

## Done test (PLAN.md D3)

| criterion | Q8_0 | Q4_0 | verdict |
|---|---|---|---|
| Perplexity ratio pinfer / llama.cpp, 584 chunks: whole 95 % CI in 0.995-1.005 | 0.99994 [0.99940, 1.00046] | 1.00074 [0.99960, 1.00184] | PASS |
| G1: KLD against F16, at most 1.05x llama.cpp's | 0.945x | 1.000x | PASS |
| G2: KLD between the engines, at most 1.5x the floor | 0.995x | 1.121x | PASS |
| G3: same-top-p, at most 1.0 pp below the floor | 0.098 pp below | 0.107 pp below | PASS |
| `eval ppl` matches `llama-perplexity` on the laptop | per-chunk NLL within 0.00013 nats on F16 (0.6B, 4 chunks); all 584 chunks' tokens equal | | PASS |

Does the perplexity CI contain 1? Q8_0: yes. Q4_0: yes, but only because of one chunk: without chunk 579 (counted from 0), Q4_0's ratio is 1.00101 [1.00000, 1.00204], which still passes clearly but leaves 1 just outside. The verdict uses all 584 chunks, as frozen. (Reported whatever the verdict, §6.4.)

## What the comparison can and cannot show

- **Equivalence, not equality.** A pass means that a perplexity difference over 0.5 % is ruled out at the 95 % level on this text, for these two files. It does not mean that the engines give identical numbers.
- **The floor.** G2 and G3 compare the engines' difference with llama.cpp's difference from itself, with flash attention off and on. They cannot see anything smaller.
- **Where quantised runs differ.** On F16 weights the engines agree to 0.00013 nats per chunk. On quantised weights single chunks differ in both directions, and by more in the full Pi runs than the laptop runs suggested (up to about 0.014 there, on a few chunks):

  | per-chunk NLL, pinfer - llama.cpp | Q8_0 | Q4_0 |
  |---|---:|---:|
  | median size | 0.004 | 0.006 |
  | largest | +0.025 (chunk 577) | -0.159 (chunk 579; pinfer scores better) |
  | next largest | +0.023 (363) | +0.100 (363), -0.091 (329) |
  | chunks above 0.02 / above 0.05 | 3 / 0 | 42 / 5 |

  **Laptop check, after the verdict** (`data/raw/m8-outliers/`): eight Q4_0 chunks, five outliers and three chosen as controls, scored again on x86. Values are differences in per-chunk NLL.

  | chunk | llama.cpp x86, flash attention off - on | llama.cpp, Pi - x86 | pinfer, Pi - x86 | pinfer - llama.cpp, Pi | pinfer - llama.cpp, x86 |
  |---:|---:|---:|---:|---:|---:|
  | 100 | -0.007 | -0.005 | 0.0000 | +0.008 | +0.004 |
  | 200 | -0.007 | +0.030 | 0.0000 | +0.036 | +0.066 |
  | 300 | -0.008 | -0.024 | 0.0000 | +0.021 | -0.002 |
  | 329 | +0.018 | +0.073 | 0.0000 | -0.091 | -0.018 |
  | 363 | +0.014 | -0.138 | 0.0000 | +0.100 | -0.039 |
  | 514 | +0.160 | +0.124 | 0.0000 | +0.079 | +0.203 |
  | 578 | -0.010 | -0.034 | 0.0000 | +0.072 | +0.037 |
  | 579 | -0.013 | +0.039 | 0.0000 | -0.159 | -0.119 |

  pinfer's scalar code on x86 and its dot-product code on the Pi give the same score to four decimals on all eight. llama.cpp moves by up to 0.16 nats between its own settings and machines, so differences of this size are not specific to pinfer. Chunk 579 stays unexplained: llama.cpp's three runs lie within 0.05 of each other there, and pinfer scores 0.11 to 0.16 better than each of them.
- **One text, one model size.** wikitext-2 only, 1.7B only. The 0.6B model was scored on 8 and 9 chunks, on the laptop.
- **F16 reference.** The F16 base for the KLD runs was made by llama.cpp on x86, not on the Pi.

## How the campaign ran

- **First start, stopped.** The first run started at 17:59:50Z on 2026-12-22 (Pi clock) and was stopped at 18:07:06Z by the agreed heat rule: 84.0 °C with the fan at full speed, lowest clock 2.20 GHz in the check made at the time, and the firmware's "frequency capped" and "throttled" flags set. The steps finished by then (input check, thread check, llama.cpp's own Q4_0 base) were kept.
- **Second start, stopped by hand after 32 s.** The script took a KLD step that had been cut off at 12 of 40 chunks for finished, because it looked for a phrase that llama.cpp also prints in its table header. Nothing was computed from that log. Since then a step counts as done only after a recorded clean exit, and the table counts every run's chunks and refuses a short one.
- **Third start, the campaign.** From 18:15:30Z, `pi/m8-pace.sh` paused the engine (SIGSTOP) at 78 °C and continued it at 68 °C. In a test with stand-in engines, a paused run gave the same output as an unpaused one. Paused time: 60 min over Q4_0's runs and 66 min over Q8_0's. Peak temperature: 80.1 °C. No sample showed a live throttle or soft-limit bit, and the lowest sampled clock was 2.400 GHz. (In the first start, 35 of 87 samples showed the soft temperature limit, and the lowest clock in the health log was 2.146 GHz.) The sticky bits from the first start stayed set throughout (0xe0000).
- **No speed figures.** These runs were outside the 75 °C validity gate, and paused. Their timings must not be used as speed results.
- **Q8_0 completion:** two starts. The main chain reached its time limit during the last step, pinfer's perplexity run, at 02:21:30Z on 2026-12-23. `pi/m8-finish.sh` continued that step from the last finished chunk at 02:23:53Z with the same build, and it ended at 03:06:35Z with all 584 chunks. Every chunk's score is computed independently of the others, so the split doesn't change the result.

## Also changed by M8

M4's table gave the F16 perplexity from a KLD base file, whose log-probabilities are clamped, so it read low: 17.37 for the 1.7B, where the direct run gives 17.84. It is corrected in `data/raw/m4/gates.md`. No gate used that column.

## Open

- Why pinfer scores Q4_0's chunk 579 0.11 to 0.16 nats better than llama.cpp on both machines.
- Why the Pi ran hotter than in M6 and M7 (hottest there: 73.3 °C) is not known. Candidates: longer continuous load, room temperature, dust, the cooler's seating. It needs an answer before M9's speed campaign.
