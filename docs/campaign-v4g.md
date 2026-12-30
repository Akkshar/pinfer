# Campaign v4g: generation speed of the engine on `main`

Planned and approved by the user on 30 December 2026, before anything had run. The binding rules are in [METHOD.md §13](METHOD.md); this file explains them and says how the campaign is started.

**The question.** The engine on `main` (190508b, with fused multiply-add) is newer than the one in the README's table (891e21e). Campaign [v4p](campaign-v4p.md) measured its prompt speed. Its generation speed was never measured for publication: a small exploratory test found no change (0.998 and 1.001), and such a test may not be quoted as a result.

**What it is good for.**

- The README's table can show one engine, the one that a reader gets from `main`, instead of the old engine plus a paragraph about the new one.
- Generation gets the two-day method. It needs it: M9 measured 1.7B Q8_0 at 1.034 [1.016, 1.039] against llama.cpp, and an extra test two and a half days later gave 1.003 [1.000, 1.005].

**What it is not.** No speed-up is expected. The likely answer is "unchanged", and some cells may end without a claim because the days differ.

## What runs

| | Short prompt | Long prompt |
|---|---|---|
| Test | tg128 | tg128@d2048 |
| Threads | 1 and 2 | 3 |
| pinfer | 891e21e and 190508b | the same two |
| llama.cpp b13385 | OpenMP and pthread build | pthread build, flash attention on and off |
| Models | 0.6B and 1.7B, Q8_0 and Q4_0 | the same four |
| Specs | `results-v4g-day1-tg128`, `-day2-tg128` | `results-v4g-day1-d2048`, `-day2-d2048` |
| Runs per day (five rounds) | 160 | 80 |
| Pi time per day, estimated | 2 h 40 min | 2 h 15 min |

Two days, about 5 h each, 480 runs altogether, after a pilot of about 20 min. The estimate adds up the measured run and cooling times of the same cells in campaigns v3a to v3e.

**Why these thread counts.** In campaign v3 every engine was fastest on 1 or 2 threads in tg128, and on 3 in tg128@d2048, which was measured on 1 to 3. Two gaps between thread counts were small: pinfer's 1.7B models at d2048 were only 1 to 2 % faster on 3 threads than on 2.

**Why one llama.cpp build for the long prompt.** On 3 threads the pthread build was the faster one for all four models, by at most 1.4 %. Flash attention off is included because llama.cpp is faster that way after a long prompt, and the README says so.

## Rules

Those of v4p ([METHOD.md §12](METHOD.md)), with these points for two tests:

- **All or nothing.** Unless all 480 runs are valid, no number is published. If they are, the table's generation rows for both tests are replaced together, whatever comes out.
- **Two ratios after a long prompt,** against llama.cpp with flash attention on and off, always together. The claim is the smaller lead.
- **Up to five attempts per run in the long-prompt part,** instead of three. The hottest cell isn't pinfer's: llama.cpp without flash attention, on 1.7B Q8_0, peaked at a median of 74.9 °C in test E, and one of its six attempts went over the limit of 75 °C. With three attempts, one unlucky run could void both days. The limit itself stays, and so does the rule that more than 10 % invalid attempts end a part.

## Before the first run

1. **Check of the generation path** (15 to 20 min). v4p compared the installed build with the laptop without the decode fusions, because it measured prompts only. Generation uses them, so the same file is compared with and without them: 20 comparisons, all identical, or nothing is measured (`pi/v4-check.sh fused`).
2. **Pilot** (about 20 min): the long prompt on 3 threads, 1.7B in both formats, both pinfer engines, three rounds. In campaign v3, pinfer's hottest run in these cells was 73.8 °C, and the engine on `main` does more work per second while it reads the prompt. One heat, throttle or clock reason and no day starts; the user decides what happens then.
3. **A quiet kernel log and throttle word 0x0** before each day, as in v4p.

## How it is started

1. The five specs say FROZEN, METHOD.md §13 is written, and `harness/analysis/v4_generation.py` has its tests, all in a commit pushed before the first run.
2. In the booked slot, `pi/v4g-push.sh` copies the scripts. It copies no program: v4g measures the files that v4p installed, and stops if they differ from v4p's record.
3. `CAMPAIGN=v4g STAGES="check pilot day1" pi/v4-queue.sh <start> <latest start> <stop by>`. A day that is cut off can go on within 12 h of its first run.
4. Once day 1 is complete: the same with `STAGES=day2`. Until 31 December this had to wait 12 h; the change and what it costs are in METHOD.md §13.
5. `CAMPAIGN=v4g pi/v4-pull.sh`, then `harness/analysis/v4_generation.py`.
6. `v4g = true` under `[report]` in `claims.toml`, then `harness/report.py`. If the campaign is valid, the README's table shows 190508b only, and `docs/RESULTS.md` keeps the earlier campaign's tables and gets a section for this one. If not, the README keeps its table and says why. `harness/analysis/v4_main.py` words both; it was written with its tests during day 1, before any speed had been read.
7. The README's own text, by hand. `harness/claims.py` fails as long as a sentence there still quotes the engine before.

Slots: about 6 h 15 min for the check, the pilot and day 1, and 5 h 30 min for day 2.
