# Campaign v4p: prompt speed with fused multiply-add

Planned on 28 December 2026 and approved by the user the same day, before anything had run. The binding rules are in [METHOD.md §12](METHOD.md); this file explains them and says how the campaign is started.

**The question.** The user keeps fused multiply-add for the engine version after M9's ([fast-math.md](fast-math.md)). A small exploratory test on the Pi showed 7.6 % and 7.8 % more speed on 512-token prompts for the two 1.7B files. That test may not be quoted as a result. This campaign measures the gain so that it can be.

## What runs

| | Pilot | Day 1 and day 2, each |
|---|---|---|
| Spec | `pilot-v4p.toml` | `results-v4p-day1.toml`, `results-v4p-day2.toml` |
| Engines | pinfer before and with the change | the same two, and llama.cpp's two builds |
| Models | 1.7B, Q8_0 and Q4_0 | 0.6B and 1.7B, Q8_0 and Q4_0 |
| Test | pp512, T = 4 | pp512, T = 3 and 4 |
| Runs | 24 (six rounds) | 160 (five rounds) |
| Pi time, estimated | 20 to 25 min | 1 h 40 min |

The estimate uses the pace of M9's extra test G, with the same prompt test and thread counts: 19 to 63 s per run, cooling included. Altogether it is about 3 h 45 min on two days.

- **Before:** campaign v3's own binary (891e21e, `~/pi-infer/m9v3`; the chain compares its sha256 with the one in v3's manifests). **With:** the engine on `main` after the merge (`~/pi-infer/m9v4`). It also contains the `--threads-decode` fix, which changes nothing without that option.
- **Gates, clocks, CPU sets and llama.cpp settings** are campaign v3's. Flash attention stays on for llama.cpp, because tests F and G showed that turning it off makes short prompts slower.
- **Only prompts.** The exploratory test found no change in generation (0.998 and 1.001). Generation speeds therefore stay M9's, with its engine commit named, and the report says that they were not measured again.

## Two days instead of one

M9 measured Qwen3-1.7B Q8_0 generation at 1.034 [1.016, 1.039] against llama.cpp. Two and a half days later an extra test gave 1.003 [1.000, 1.005]. The intervals don't overlap, so the spread inside one day understates the spread between days.

For 512-token prompts, the evaluation below was tried on M9's own runs from two days (campaign v3 and test G; pinfer against llama.cpp's pthread build, each at its best thread count):

| Model | First day | Second day | Shift | The rule below would say |
|---|---|---|---|---|
| 1.7B Q8_0 | 1.470 [1.466, 1.480] | 1.463 [1.455, 1.476] | 0.4 % | pinfer faster |
| 1.7B Q4_0 | 0.905 [0.899, 0.912] | 0.919 [0.899, 0.930] | 1.5 % | pinfer slower |
| 0.6B Q8_0 | 0.997 [0.988, 1.007] | 1.047 [0.994, 1.076] | 5.0 % | differs between the days |
| 0.6B Q4_0 | 0.864 [0.860, 0.867] | 0.895 [0.843, 0.926] | 3.6 % | differs between the days |

The 0.6B models scattered much more on the second day, when the Wi-Fi errors (below) were also running. Whether those are the reason isn't known. The 1.7B models are the ones that count here; for the 0.6B models this campaign may end without a claim.

So the ten rounds are split into two days with five each:

- A ratio is always taken inside one day. The published ratio is the geometric mean of both days' ratios, with a bootstrap that resamples inside each day.
- The words "faster" and "slower" need the project's 3 % and an interval without 1, as before, **and** both days on their own on the same side of 1.
- If the two days' ratios differ by more than 3 %, the report says that the days differ and makes no claim.
- Both days' ratios are printed next to the combined one.
- The days start at least 12 h apart and use the same files, compared by checksum.
- Unless all 320 runs are valid, no number is published.

`harness/analysis/v4_prompt.py` applies this. It was written with its tests before any run.

## Before the first run

1. **The merge,** so that the measured engine is the one on `main`. Done on 28 December (190508b).
2. **Output check.** The new engine's output differs from v3's on purpose, so M9's check against the older binary doesn't work here. Instead the Pi's logits and greedy tokens on 1 to 4 threads must be byte-identical to those of the same commit on the laptop, for all four models. `pi/v4-check.sh refs` writes the laptop's checksums, and `same` compares the installed binary with them. It passes only with 16 of 16 identical runs, the same commit and the same prompts.
3. **Quiet kernel log.** During F and G the Pi's Wi-Fi driver wrote about one error per second to the serial console, which took about 2 % of one core. A day starts only if the kernel wrote fewer than 30 lines in the last five minutes, and the count during the runs is reported (`pi/v4-check.sh quiet` and `count`). A kernel log that can't be read counts as not quiet.
4. **Pilot.** One heat, throttle or clock reason and the campaign doesn't start. The new engine does more work per second, and in the exploratory test the nine runs that started at 55 °C or less peaked at 73.3 °C, close to the limit of 75 °C. What happens after a failed pilot is the user's decision, written down before any further run.
5. **A fresh day.** The Pi's throttle word must be 0x0, which after a throttle takes a reboot. The chain checks this and never reboots.

## How it is started

1. On the merged commit, on the laptop: `pi/v4-check.sh refs` with that commit's own build, saved as `target/v4-refs.txt`.
2. `SRC=<checkout of that commit> STAGE_ONLY=1 pi/v4-deploy.sh` builds the Pi's binaries. It refuses a commit that isn't on `main` or lacks fused multiply-add. The chain's scripts come from the repository it is started in, which may be ahead of `main`. In the booked slot, `PUSH_ONLY=1 pi/v4-deploy.sh` copies them under the pi-lock and compares every file.
3. The specs' headers say FROZEN, and METHOD.md §12 is written, in a commit pushed before the first run.
4. Day 1: `STAGES="check pilot day1" pi/v4-queue.sh <start> <latest start> <stop by>`. It needs about 2 h 40 min: 10 for the check, 25 for the pilot, 100 for the day, and room.
5. Day 2, at least 12 h after day 1's last run: `STAGES="day2" pi/v4-queue.sh ...`, about 2 h 5 min.
6. Afterwards, on the laptop: `pi/v4-pull.sh`, commit the data, add `v4p = ["results-v4p-day1", "results-v4p-day2"]` to `[report]` in claims.toml, then `report.py` and `claims.py --update`. The report then has its own section in RESULTS.md and a note under the README's table (`harness/analysis/v4_report.py`). By hand: the README's and the write-up's sentences on the changed engine.

`pi/v4-chain.sh` applies the rules on the Pi, first when it is queued and again before it measures:

- No run without a passed output check of exactly the installed binary, and none unless `~/pi-infer/m9v3` still holds campaign v3's checked binary.
- No day without a complete, clean pilot. After a failed pilot it refuses everything.
- Day 1 and day 2 never share a chain, and day 2 waits for day 1 to be complete.
- A day that was cut off can go on only within 12 h of its first run. The evaluation refuses a day that took more than 14 h.
- If the kernel log is noisy, it looks again every minute and gives up after 15 tries.

## Tested so far

On the laptop, with a fake Pi: `pi/v4-check-test.sh` (36 cases) and `pi/v4-chain-test.sh` (33 for the chain, 22 for queue and deploy). Three deliberate breaks (no quiet check, no 12-hour gap, no comparison after copying) were each noticed. On the Pi, the check, the pilot and day 1 have run (see below). Its kernel log can be read without root, as M9 did on 28 December; if it ever can't, the chain refuses to start a day.

`pi/v4-pull.sh` copies the runs and the chain's logs back and compares every file (`pi/v4-pull-test.sh`, 7 cases). It refuses while a chain runs or waits.

## Progress

Night of 28 to 29 December 2026 (IST), kernel 6.12.105-lab+, no reboot in between:

- **Output check:** passed, 16 of 16 results identical to the laptop's, and the crate's tests pass on the Pi.
- **Pilot:** 24 of 24 runs valid, no heat, throttle or clock reason, 1 kernel line in 1122 s.
- **Day 1:** 160 of 160 runs valid on the first attempt, 00:08 to 01:29, 1 kernel line in 5048 s. Throttle word 0x0 before and after.
- **Day 2:** the afternoon of 29 December, 13 h after day 1 had ended. 160 of 160 runs valid on the first attempt, 14:48 to 16:11, 0 kernel lines in 5298 s. Throttle word 0x0 before and after. No reboot since day 1.
- **Evaluation:** 29 December, 16:14, with `harness/analysis/v4_prompt.py` as frozen before the pilot. The result is in [RESULTS.md](RESULTS.md).

`runs.jsonl` holds one record more than that per session, the uncounted warm-up. Day 1's speeds stayed unread until day 2 was in.

## The user's decision

Approved on 28 December 2026 ("Book it"): this small campaign, prompts only, on 29 and 30 December. Late on 28 December the user moved day 1 forward to that night ("Start it tonight") and day 2 to the afternoon of 29 December ("Tuesday 14:45"). Repeating all of M9's table would take about 18 h (v3's blocks took 4.8, 1.8, 7.1 and 3.8 h) and is left for a larger change, such as the K-quant formats.
