# Campaign v4g: generation speed of the engine on `main`

Proposal, 30 December 2026. **Not approved and not frozen; nothing has run.** The specs and the evaluation are written only after the user's yes.

**The question.** The engine on `main` (190508b, with fused multiply-add) is newer than the one in the README's table (891e21e). Campaign [v4p](campaign-v4p.md) measured its prompt speed. Its generation speed was never measured for publication: a small exploratory test found no change (0.998 and 1.001), and such a test may not be quoted as a result.

**What it is good for.**

- The README's table can show one engine, the one that a reader gets from `main`, instead of the old engine plus a paragraph about the new one.
- Generation gets the two-day method. It needs it: M9 measured 1.7B Q8_0 at 1.034 [1.016, 1.039] against llama.cpp, and an extra test two and a half days later gave 1.003 [1.000, 1.005].

**What it is not.** No speed-up is expected. The likely answer is "unchanged", and some cells may end without a claim because the days differ.

## What would run

| | Short prompt | Long prompt |
|---|---|---|
| Test | tg128 | tg128@d2048 |
| Threads | 1 and 2 | 3 |
| pinfer | 891e21e and 190508b | the same two |
| llama.cpp b13385 | OpenMP and pthread build | pthread build, flash attention on and off |
| Models | 0.6B and 1.7B, Q8_0 and Q4_0 | the same four |
| Runs per day (five rounds) | 160 | 80 |
| Pi time per day, estimated | 2 h 40 min | 2 h 15 min |

Two days, about 5 h each, 480 runs altogether, after a pilot of about 20 min. The estimate adds up the measured run and cooling times of the same cells in campaigns v3a to v3e.

**Why these thread counts.** In campaign v3 every engine was fastest on 1 or 2 threads in tg128, and on 3 in tg128@d2048, which was measured on 1 to 3. Two gaps between thread counts were small: pinfer's 1.7B models at d2048 were only 1 to 2 % faster on 3 threads than on 2.

**Why one llama.cpp build for the long prompt.** On 3 threads the pthread build was the faster one for all four models, by at most 1.4 %. Flash attention off is included because llama.cpp is faster that way after a long prompt, and the README says so.

## Rules

Those of v4p ([METHOD.md §12](METHOD.md)), unchanged:

- Ratios are taken inside one day. The published ratio is the geometric mean of both days, with a bootstrap that resamples inside each day.
- "Faster" and "slower" need 3 %, an interval without 1, and both days on the same side of 1.
- If the days differ by more than 3 %, the report says so and makes no claim.
- The days start at least 12 h apart, with the same files, compared by checksum.
- Unless all 480 runs are valid, no number is published.
- The same gates, clocks and quiet-log check, and throttled=0x0 before each day.

One rule is new, because the outcome could tempt: **whatever comes out replaces the table's generation rows for both tests together.** Rows are not picked one by one.

## Still to do after a yes

1. Specs for both tests and days, METHOD.md §13, and the evaluation with its tests: `harness/analysis/v4_prompt.py` extended to these tests. All committed before the first run.
2. A pilot of about 20 min: the long prompt on 3 threads, 1.7B in both formats, both pinfer engines, three rounds. In campaign v3 these runs reached 74.9 °C, and the gate is 75. The engine on `main` does more work per second while it reads the prompt, so it may get hotter. One heat, throttle or clock reason and the campaign doesn't start; the user decides what happens then.
3. Two booked slots of 5 h 30 min.

## Cheaper versions

| Version | Pi time in total | What is lost |
|---|---|---|
| Both tests | about 10 h | nothing |
| Only tg128 | about 5 h 20 min | the long-prompt rows stay with the old engine |
| None | 0 | the table stays with the old engine, as it says today |
