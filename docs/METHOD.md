# Measurement method (v1, the llama.cpp baseline)

This file is the analysis rule PLAN.md §4.4 asks for. It is committed before the
baseline campaign runs and is not edited for that campaign afterwards. A later
change gets a new version heading, and campaigns name the version they used.
The KLD thresholds (PLAN.md §4.6) are added before W12.

## 1. What a run is

- A **run** is one `llama-bench` process: `-m <gguf> -t <T> -p 512 -n 128 -r 1
  -o jsonl` plus the spec's engine arguments (`-fa on -ctk f16 -ctv f16 -b 2048
  -ub 512`). It gives both tests, pp512 and tg128. The value of a test is
  llama-bench's `avg_ts` (tokens/s) for its single repetition. llama-bench's own
  in-process warm-up runs first and is not timed.
- **CPU sets** (PLAN.md §3.5): T=1 → {3}, T=2 → {2,3}, T=3 → {1,2,3}, T=4 →
  {0,1,2,3}. The runner and the thermal logger are pinned to CPU0.
  - OpenMP build (`llama-default`): the process is pinned to the set and
    `OMP_PROC_BIND=close OMP_PLACES=cores` pins its threads. This build ignores
    `-C` (llama.cpp PR #8672).
  - pthread build (`llama-pthread`): the process is pinned to the set and
    given `-C <mask> --cpu-strict 1`.
- A **combo** is (engine build, model, T). Round r runs every combo once, in an
  order shuffled by SplitMix64 from (order_seed, r). N rounds give N runs per
  cell (combo × test). Engines are therefore interleaved, never run as "all A,
  then all B".
- **Warm-up.** Model files are read in full at session start for the sha256
  check, so the page cache is warm. Then one full run of the first pending combo
  is made and discarded (`warmup: true`). PLAN.md §4.4 asked for one warm-up per
  (engine, model, T) block. Interleaving leaves no such blocks, so this session
  warm-up plus llama-bench's own warm-up replaces it.
- Each run is wrapped by `pinfer-measure` logic: fork/exec, PMU counters
  attached before exec (user-space only, `perf_event_paranoid=2`), peak RSS
  (`ru_maxrss`, plus anon/file RSS from `/proc/<pid>/statm` every 50 ms; statm
  replaces PLAN's `smaps_rollup`, which costs more per sample), utime/stime.

## 2. Validity gates

A run is **invalid** if any of these hold (the reason is recorded). Invalid
runs are retried at the end of their round, up to `max_attempts` (3) attempts
per run id.

| Gate | Rule | Reason string |
|---|---|---|
| 1 | `get_throttled` bits 0–3 set at any 1 Hz sample in the run | `throttled_now:0x…` |
| 2 | Sticky bits 16–19 newly set between the pre- and post-run reads | `sticky_new:0x…` |
| 3 | Temperature ≥ 75 °C at any sample (68 °C until 2026-12-20, see below) | `temp_max:…` |
| 4 | Start temperature > 55 °C. The runner first waits for ≤ 55 °C (capped at 600 s) | `start_temp:…` |
| 5 | Clock canary (fixed dependent-add loop on each run CPU) < 2.35 GHz before or after | `canary_pre:…`, `canary_post:…` |
| 5b | Any 1 Hz firmware `measure_clock arm` sample < 2.35 GHz (added in M1) | `clock_dip:…` |
| 6 | At start: busy CPUs over a 2 s `/proc/stat` window > 0.5, or a process that is not ours > 5 % of a CPU. The runner waits up to 60 s first | `busy_cpus:…`, `busy_proc:…` |
| — | Engine exit code ≠ 0, timeout or signal | `engine_exit` |
| — | A spec test missing from llama-bench's output | `tests_missing` |

Gate 3 was 68 °C when the firmware's `temp_limit` was 70 (set by the RT
study). In the rt-v2 pilot (`data/raw/pilot-m1-rtv2/`) the firmware soft
limit (throttled bit 3) tripped at 65.6–69.4 °C, median 67.75 °C, with the
fan at full: 36 of 56 attempts were invalid and 1.7B at T ≥ 3 never
finished a valid run. On 2026-12-20, with the user's OK, `temp_limit` went
back to the Pi 5 default of 85 and gate 3 rose to 75 °C. Gates 1 and 5b
still invalidate any run the firmware throttles, so the higher limit
cannot let a throttled run through; it only stops runs that the firmware
would not have throttled from being thrown away. The baseline records
`temp_limit` and every run's peak temperature.

Gate 6 differs from PLAN.md's "loadavg > 0.5". The 1-minute load average
includes our own previous run, so waiting for it to fall would add about two
minutes per run. The load average is still recorded.

**Flags** are recorded and do not invalidate a run:
- `sticky_preset:…`: sticky bits that were already set before the run.
- `pilot`, `kernel-mismatch`, `no-benchmode`.
- `pmu-multiplexed`: a counter ran for < 99.9 % of its enabled time.
- `throttle-unverified`, `no-temp-samples`.

Sessions run with bench mode on (governor `performance`, fan state 4, through
`pinfer-benchmode`). Ceilings (`membw`, `peakops`) are measured at the start
and end of every session.

## 3. Campaign integrity

- The spec (`campaigns/<name>.toml`) is committed before the campaign starts.
  For a non-pilot campaign the runner refuses:
  - a spec with no commit, or a working copy that differs from it;
  - a kernel other than `expect_kernel`;
  - the debug options `--no-benchmode`, `--skip-ceilings` and `--max-runs`.
- The manifest stores the spec text, its commit and blob sha256, and per
  session: kernel, firmware clock and throttle readings (mailbox and
  `vcgencmd`, cross-checked), the environment snapshot and the clock offset.
  The Pi clock is wrong, so the laptop's UTC time is passed at launch and
  recorded next to Pi time.
- Sessions are at most 170 minutes. The runner resumes a campaign by skipping
  run ids that already have a valid record.
- **Pilot** campaigns (`kind = "pilot"`) exercise the method on a kernel other
  than the benchmark kernel. Their tables carry a PILOT banner and are never
  reported as the baseline.

## 4. Statistics and the table

`harness/analysis/baseline_table.py` reads only `data/raw/<campaign>/` and
writes `data/derived/<campaign>/baseline.{csv,md}`. Nothing in them is typed by
hand.

- Records with `warmup: true` are skipped. Stopped runs (runner signal) are not
  attempts. Each valid run id counts once.
- Per cell: n valid, median, Q1 and Q3 (linear interpolation), min, max, and the
  median peak RSS.
- Invalid % = invalid attempts / attempts of that combo.
- Best engine = the higher median.
- Engine ratio = median(llama-default) / median(llama-pthread), with a bootstrap
  95 % CI: each engine's runs are resampled on their own, 10,000 resamples,
  percentile method, numpy seed 20261225.
- Claim words (PLAN.md §4.4):
  - "faster" or "slower" only when the CI excludes 1.0 and the difference is
    ≥ 3 %;
  - "parity" when the CI lies within [0.97, 1.03];
  - otherwise "no detectable difference".
- Ceilings: membw GB/s (1e9 bytes/s, STREAM byte counting) and peakops GOP/s,
  each the median of the session start and end measurements. A > 3 % change
  between start and end flags the campaign.

## 5. W2 done test (PLAN.md §6.1)

These are computed by the table script on the benchmark kernel:
- membw read, T=1, largest size ≥ 256 MiB: within ±15 % of 13.8 GB/s.
- peakops sdot, T=1: ≥ 95 % of 153.6 GOP/s per core.
- Qwen3-0.6B Q4_0 tg128, best cell: within ±25 % of ~25 tok/s. This is a
  sanity check only.
