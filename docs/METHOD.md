# Measurement method (v1, the llama.cpp baseline)

This file is the analysis rule PLAN.md §4.4 asks for. It is committed before the
baseline campaign runs and is not edited for that campaign afterwards. A later
change gets a new version heading, and campaigns name the version they used.
The accuracy gates against llama.cpp (PLAN.md §4.6) are §6, added as v2 on
2026-12-20 from the first M4 measurement and committed before the data they
judge (the 1.7B runs and the Q4_0 floors) were read.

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
- Raw data is never edited, with one exception, made on 2026-12-28 before
  publishing: the board's Ethernet hardware address in the environment
  snapshots, and a Windows folder name in three build and test logs of M3, are
  masked. No measurement was touched. On 2026-12-29 the same was done in the
  repository's history. Data, specs and results keep the original commit ids;
  [COMMIT-IDS.md](COMMIT-IDS.md) leads to the ids in this repository.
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
- **baseline-v1: flagged and accepted (2026-12-21, user: "Accept both").**
  Seven membw cells moved more than 3 % between the start and end of s02:
  - copy and triad at 1 MiB, T=1–2, by 5–8 %;
  - read at 1 MiB, T=3, by +3.2 %;
  - copy and triad at 512 MiB, T=4, by −3.3 % and +3.6 %.

  The flag was accepted as measurement noise, not drift, for three reasons:
  1. **No trend.** The same cells move just as much, in both directions,
     between s01 start and s02 start (17 h apart, same boot).
  2. **Known noisy size.** 1 MiB per thread is past the 512 KiB private L2 and
     inside the 2 MiB shared L3, where small placement changes move the result.
  3. **The ceilings and the benchmark held.**
     - Read at 512 MiB moved ≤ 2.5 % within s02 at every T, and peakops
       ≤ 0.46 %.
     - 63 of the 64 benchmark cells have s01 and s02 medians within 1 %. The
       largest gap is −1.44 %, in the noisy 1.7B Q8_0 pp512 T=4 cell.

  The flag stays printed in `data/derived/baseline-v1/baseline.md`.

## 5. W2 done test (PLAN.md §6.1)

These are computed by the table script on the benchmark kernel:
- membw read, T=1, largest size ≥ 256 MiB: within ±15 % of 13.8 GB/s.
- peakops sdot, T=1: ≥ 95 % of 153.6 GOP/s per core.
- Qwen3-0.6B Q4_0 tg128, best cell: within ±25 % of 32.3 tok/s. This is a
  sanity check only. The table script reads this line; until 2026-12-21 the
  anchor was ~25 tok/s (see below).

**Correction to the sanity anchor (2026-12-21, user: "Accept both").** The
~25 tok/s anchor came from a different setup: Qwen3-0.6B **Q4_K_M** at 4
threads, on another board, build and cooling (PLAN.md §2, syaffers).

The corrected estimate comes from the DRAM read limit:
- **Bytes per token.** Decode reads every weight once per token. Qwen3-0.6B
  ties its output head to the embedding, so the head reads the whole embedding
  matrix too. Bytes per token are therefore about the file size:
  428,976,256 B (`campaigns/baseline-v1.toml`, sha256-checked at each session
  start). The KV cache adds at most ~1.7 % at depth ≤ 128.
- **Estimate.** membw read, T=1, 512 MiB is 13.85 GB/s, so the estimate is
  13.85 / 0.429 = **32.3 tok/s**.

baseline-v1 measured **33.4 tok/s** (llama-pthread, T=2, median of 10), 3 %
above the estimate and well inside ±25 %. The closest published anchor agrees:
Qwen2.5-0.5B Q4_0 reaches 33.8 tok/s at 2 threads (disc #30069).

The implied bandwidth is 33.4 × 0.429 GB = 14.3 GB/s. That is 3 % above
membw's T=1 read figure and 9 % above its T=2 figure (13.17 GB/s). So membw's
read kernel is close to the DRAM limit but not exactly at it, and the M9
roofline should use whichever is higher.

The table script reads the anchor from the done-test line above.

## 6. Accuracy gates against llama.cpp (v3, 2026-12-22)

PLAN.md §4.6 left these thresholds to the first M4 measurement. This section
fixes them. §6.1–6.3 are v2 (2026-12-20), unchanged; §6.4 is v3 (2026-12-22).
A later change gets a v4 heading.

### 6.1 Measurement

- **Text and tokens.** wikitext-2-raw `wiki.test.raw`. llama.cpp tokenises it;
  `pinfer eval kld --check-tokens` confirms pinfer's tokenizer gives the same
  ids for the tokens used.
- **Chunks.** `llama-perplexity` (b13385) with `-c 512 --chunks N`: N chunks
  of 512 tokens, BOS first, the second half of each chunk scored (255 tokens
  per chunk). Milestone checks use N = 9 (2,295 scored tokens); the M8
  quality campaign uses N = 40 under the same rules.
- **llama.cpp settings.** Its defaults on the CPU: flash attention on and an
  f16 KV cache (`-fa on -ctk f16 -ctv f16`). The threads are all cores;
  llama.cpp gives bit-identical results at other thread counts (KLD 0,
  same-top 100 % at T = 6 vs 20).
- **pinfer settings.** `--numerics quant`, its default: Q8_0 activations and
  integer block dots for Q8_0/Q4_0 weights, f16 KV cache, f32 attention. It
  reads the same base file and computes llama-perplexity's statistics with a
  port of its code (`crates/pinfer-cli/src/kld.rs`).
- **Three base files per model.**
  - `--kl-divergence-base` from the F16 model.
  - `--kl-divergence-base` from llama.cpp on the quantised file itself.
  - The floor run below.
- **The floor**, measured per model × quant type: llama.cpp on the same file
  with flash attention off (`-fa off -ctk f16 -ctv f16`), scored against its
  own flash-attention base. This is how far llama.cpp drifts from itself when
  one correct arithmetic path replaces another.
- **Reader and writer cross-check.** pinfer writes its log-probabilities with
  `--save-logits`, and llama-perplexity scores llama.cpp against that file.
  It must agree with pinfer's own number to within the stated ±.
- **Scripts.** `harness/m4_kld.sh` (bases, both engines against F16 and each
  other, cross-check), `harness/m4_kld_floor.sh` (floors) and
  `harness/m4_kld_diag.sh` (the attention diagnosis in §6.3). Logs and JSON go
  under `data/raw/m4/<size>/`. Base files (~0.7 GB each at N = 9) stay
  outside git.

### 6.2 Gates

Every model × quant type pinfer supports must pass all three. The values are
llama-perplexity's means, reported with its ± uncertainty.

| Gate | Rule | Meaning |
|---|---|---|
| G1 | KLD(pinfer vs F16) ≤ 1.05 × KLD(llama.cpp vs F16) | pinfer loses no more quality to quantisation than llama.cpp does |
| G2 | KLD(pinfer vs llama.cpp, same file) ≤ 1.5 × KLD(floor) | the engines differ no more than llama.cpp differs from itself |
| G3 | same-top-p(pinfer vs llama.cpp) ≥ same-top-p(floor) − 1.0 pp | the same, for the most likely token |

These gates cannot see differences below the floor. Arithmetic at the ulp
level is checked elsewhere:
- the f32 golden test against HF fp32 (PLAN.md §4.6; NMSE < 1e-6, identical
  top-1 and greedy tokens);
- unit tests: Q8_0 activation rounding matches ggml's (round half to even,
  fp16 scale), and the block dots equal f64 on the quantised operands
  (`crates/pinfer-kernels/src/quant.rs`, `crates/pinfer-model/src/tests.rs`).

**G1 at N = 9 can turn on one token.** G1 compares means over 2,295
tokens, so a single outlier can move it. pinfer's f32-KV variant of 1.7B
Q8_0 (not the gated configuration) scored 1.19× llama.cpp's KLD against
F16 (0.00369 ± 0.00069). One token, with KLD 1.57, added ~0.00068 to the
mean; the median KLD matched llama.cpp's (0.00152 vs 0.00150). The gated
f16-KV run gives 1.029. M8's N = 40 shrinks a single token's share of the
mean about 4.4×. Raw log:
`data/raw/m4/1.7b/floor-q8_0/pinfer-quant-f32kv-vs-f16.log`.

The PPL comparison is §6.4.

### 6.3 Why PLAN.md's provisional bars were replaced

PLAN.md §4.6 proposed KLD(pinfer vs llama.cpp) ≤ max(0.1 × quant KLD, 1e-4)
and same-top-p ≥ 99 %. On Qwen3-0.6B Q8_0 (N = 9) no two correct
implementations meet those bars. Each comparison below changes one thing:

| Comparison | KLD | same-top-p |
|---|---:|---:|
| llama.cpp, T = 6 vs T = 20 | 0 | 100 % |
| pinfer f32 reference numerics, f16 vs f32 KV cache | < 5e-7 | 99.87 % |
| pinfer quant numerics, f16 vs f32 KV cache | 0.00156 ± 0.00005 | 97.30 ± 0.34 % |
| llama.cpp, flash attention off vs on | 0.00140 ± 0.00004 | 97.56 ± 0.32 % |
| pinfer vs llama.cpp (both defaults) | 0.00147 ± 0.00004 | 97.30 ± 0.34 % |
| for scale: llama.cpp Q8_0 vs F16 | 0.00250 ± 0.00007 | 96.91 ± 0.36 % |

Q8_0 activation quantisation rounds every matmul input to 8 bits per
32-value block. A one-ulp difference anywhere upstream flips some of those
roundings by a whole step (1/127 of the block's largest value). Those flips
spread through the layers until the two runs carry independent rounding
noise. With f32 activations the same KV change gives KLD < 5e-7. The floor
therefore comes from the quantised arithmetic itself, not from either
engine.

Scoring every variant against llama.cpp with f32 attention (`-fa off -ctk f32
-ctv f32`) gives the same picture: llama.cpp FA + f16 KV 0.00153 / 97.08 %,
llama.cpp no FA + f16 KV 0.00150 / 97.60 %, pinfer quant 0.00150 / 97.17 %.
G1's spread at N = 9: pinfer's f16-KV and f32-KV runs give 0.98× and 1.03×
llama.cpp's KLD against F16, so 1.05 is about two standard deviations.
Raw logs: `data/raw/m4/0.6b/{floor,diag}-q8_0/`.

### 6.4 v3 (2026-12-22): perplexity equivalence within ±0.5 %

The user chose this rule on 2026-12-22. It was committed before any full-file
perplexity result existed, and it doesn't change after that.

- **Text.** All of wikitext-2-raw `wiki.test.raw`, tokenised once: 299,078
  tokens, cut into 584 chunks of 512 with the remainder dropped. In each chunk
  positions 256–510 are scored, each against the token that follows (255 per
  chunk, 148,920 in all). Both engines read the same quantised GGUF.
- **Statistic.** The PPL ratio pinfer / llama.cpp = exp(mean over chunks of
  NLL_pinfer − NLL_llama.cpp), where NLL is a chunk's mean negative
  log-likelihood.
- **Interval.** Paired bootstrap over chunks: 10,000 resamples of the per-chunk
  differences, percentile method, 95 %, numpy seed 20261225 (§4's convention).
- **Pass.** The whole CI lies within [0.995, 1.005], for Qwen3-1.7B Q8_0 and for
  Qwen3-1.7B Q4_0, each on its own. A point estimate inside the margin isn't
  enough.
- **Also reported.** Whether each CI contains 1, whatever the verdict. If one
  doesn't, the table says so.
- **Why not "the CI contains 0" (PLAN.md §4.6's first rule).** M4's 9 chunks
  give a per-chunk SD of the paired difference of 0.0062 (Q8_0) and 0.0100
  (Q4_0), so a 95 % CI of about ±0.05 % and ±0.08 % PPL over 584 chunks. At
  that precision the old rule fails one of the two tests about 10 % of the time
  when the engines are equal, and it fails harmless differences of 0.1 %. It
  also rewards a noisy measurement, which an equivalence test doesn't.

**How it is measured (M8).**

- *pinfer:* `pinfer eval ppl`. It writes each chunk's NLL sum at full
  precision as the chunk finishes, and resumes a stopped run.
- *llama.cpp:* `llama-perplexity --ppl-output-type 1`, which prints the running
  mean NLL to 6 decimals. The default output prints the running PPL to 4
  decimals, too coarse to recover single chunks. Undoing the running mean leaves
  an error of about 0.0002 nats in the last chunks; the errors telescope, so
  the mean over the file is good to 5e-7.
- *Never from a KLD run's base side.* The base file clamps log-probabilities to
  16 below the maximum logit, so a PPL computed from it reads low (17.37 against
  the true 17.84 for 1.7B F16 at N = 9). M4's `gates.md` had this error in its
  "PPL F16" column; M8 corrected it. No gate used that column.
- *KLD at N = 40:* the base is the x86 llama.cpp build's F16 run
  (`data/raw/m8/base-f16/`); every quantised run is on the Pi.
- *Same tokens, same scoring* (laptop, before any Pi run; `data/raw/m8/match/`,
  `harness/m8_match.sh`, `m8_quality.py match`):
  - pinfer's ids equal llama-perplexity's for all 584 chunks (299,008 tokens).
  - With 0.6B F16, which has no activation rounding, the per-chunk NLL differs
    by at most 0.00013 nats over 4 chunks (PPL 19.3282 against 19.3285).
  - With quantised weights the engines' own rounding shows: at most 0.0107
    (0.6B, 8 chunks) and 0.0136 nats (1.7B, 4 chunks) per chunk.
  - `eval ppl` gives the PPL of M4's `eval kld` runs to every printed digit
    (0.6B Q8_0 and Q4_0, 9 chunks).
- *Scripts:* `pi/m8-block.sh` runs one quant type;
  `harness/analysis/m8_quality.py` computes the table.

## 7. M6: Q4_0 decode, fusion A/B, profiler (2026-12-22)

Everything in §1–4 applies; these are the M6-specific rules, fixed before the
data (specs in `campaigns/m6-*.toml`, committed before the runs).

- **Benchmode is a precondition.** `pinfer-benchmode on` must succeed (governor
  `performance`, fan at 4/4). If the Pi's fan device is missing or a stale
  benchmode state file exists, the chain refuses to start (`pi/m6-chain.sh`
  pre-flight): on 2026-12-21 a reboot left `cooling_fan` disabled in the device
  tree, `on` failed half-way, and no run was taken until the user rebooted the
  Pi. The failed attempt measured nothing (0 valid runs, kept in
  `data/raw/m6-windowB-logs/`).
- **Decode done test.** Qwen3-1.7B Q4_0, tg128, N = 5 interleaved, T = 1–4;
  pinfer at its best T over llama.cpp (pthread build, same file) at its best T,
  ratio of medians with a bootstrap 95 % CI (10,000 resamples, seed 20270205);
  pass at ≥ 0.8. Same-T ratios are reported too. The 0.6B model is reported with
  the same rule. `pinfer-greedy` feeds back the arg-max so the head fusion
  applies; the plain `pinfer` engine is llama-bench semantics.
- **Fusion A/B.** One campaign, T = 2 (pinfer's fastest thread count in
  Window A), N = 10, every variant `--greedy`: `fuse-none`, each of the five
  fusions alone, `fuse-all`, and `legacy-m5` (`--fuse none --no-fast`, the M5
  general pass). A fusion "helps" only if the ratio's CI excludes 1.0 and the
  gain is ≥ 3 %; parity is |ratio − 1| ≤ 3 % with the CI inside [0.97, 1.03].
  The library default stays `--fuse none`; nothing that does not help is on by
  default. *(Changed 2026-12-22 for M7, a planning-session decision the user
  may override: the CLI default of `--fuse` is now `all`. All five fusions keep
  the log-probabilities byte-identical to M5, and together they are the
  fastest measured configuration, 1.058× [1.055, 1.060] against `none` at
  T = 2, so the default reproduces the published M6 decode figure. The
  library default (`Model::repack`) is still no fusion.)*
- **Q8_0 regression.** Each M6 build is compared with M5's *same build* (musl
  with musl, glibc with glibc) at the same T; a regression is a CI below 1.0
  and ≥ 3 % down. T = 1 is the done-test gate.
- **Profiler.** `--features prof` per-op and per-layer `cntvct_el0` timers; the
  table counts only if the ops cover ≥ 95 % of the token's wall time. Bytes are
  the weight bytes streamed per product; GB/s is against the campaign's
  membw read ceiling at the same T.
- **Window A** (kernels, GEMV, prefetch sweep, profile, ABBA pre-screen) is a
  pre-screen to choose T and to catch problems; it is not a result.

## 8. M7: prefill GEMM, tiled attention, per-phase threads (2026-12-22)

Everything in §1–4 and §7 applies; these are the M7-specific rules, fixed
before the data (specs in `campaigns/m7-*.toml` and `pi/m7-window1.sh`,
committed before the runs). The validity gates are unchanged (§2: 75 °C,
throttle bits 0, clock canary and firmware samples ≥ 2.35 GHz, i.e. the
2.4 GHz clock held; ceilings at the start and end).

- **What changed in the engine.**
  - *Prefill GEMM.* A product of a repacked Q8_0/Q4_0 matrix with
    t ≥ `--gemm-min-tokens` (default 2) tokens quantises the tokens once into
    4-token panels and runs an SDOT-by-element GEMM (micro-tile GM × PN,
    GM = 1–3 row groups of 4, PN = 1–2 panels; L2 blocking NC tokens, K
    blocking KC blocks; M7's default `--gemm-blocking 1,2,64,64`, chosen from
    window 1, and `1,2,128,128` since 2026-12-25, see below). Threads take a
    TM × TN grid over row groups × panels (default all threads over the row
    groups; `--gemm-grid`). `--gemm-min-tokens 0` is the M6 path (the GEMV
    once per token). Every output is bit-identical to the GEMV: the GEMM keeps
    the GEMV's per-block float order (tests on the host, under QEMU A76 and
    on the Pi, `PINFER_ISA=scalar` included).
  - *Tiled attention.* Prefill attention runs in tiles of 16 query rows × one
    KV head (keys and values read once per tile, shared by the GQA heads),
    with the same operations per query row in the same order as before, so
    again bit-identical. Decode attention is unchanged in M7 (since campaign
    v2's build of 2026-12-24 it runs in the same tiles, split over the
    threads by KV head).
  - *Per-phase threads.* `--threads-decode N` sets the decode path's threads
    apart from `-t` (prefill); unset, both are `-t`. The pool is sized for the
    larger and wakes only the threads a job uses.
  - *Pinning order.* Worker i now takes the i-th CPU from the end of the
    allowed set (T = 2 in the campaign set {2,3} → CPUs 3 and 2), so a job
    using k of the pool's threads runs on the same CPU set as a k-thread
    run. The campaign CPU sets are unchanged, so for every T the threads run
    on the same CPUs as in M6.
- **Done test.** `m7-prefill`: Qwen3-1.7B Q8_0 and Q4_0 pp512, pinfer against
  both llama.cpp b13385 builds (OpenMP and pthread) in one interleaved
  session, T = 1–4, N = 5. Pass: pinfer ≥ 0.6 × llama.cpp at T = 4 for each
  quant, against the faster llama.cpp build at T = 4 (ratio of medians,
  bootstrap 95 % CI as in §7). The ratio at each engine's best T is reported
  beside it. llama.cpp's 1.7B Q8_0 pp512 is lower at T = 4 than at T = 3
  (42.3 vs 59.6 tok/s in M1); window 1 probes it, and the claim is stated
  at both T = 4 and the best T whatever the probe finds, so the anomaly
  cannot flatter pinfer. The 0.6B table (`m7-prefill-06b`, N = 3) has no gate.
- **GEMM efficiency.** `pinfer gemm` reports GOP/s = 2 · rows · cols ·
  tokens / time and the share of the SDOT peak, 153.5 GOP/s per core
  (2 SDOT/cycle × 32 operations × 2.4 GHz). Panel quantisation is timed
  apart and not in the GOP/s.
- **Tile sweep (window 1).** The default blocking for the done test is chosen
  from window 1's `pinfer gemm` sweep on the 1.7B prefill shapes (gate/up
  6144 × 2048 and down 2048 × 6144 weigh most) and its pp512 smoke, before
  `m7-prefill` runs; the choice and its data are recorded in the results.
  *Chosen 2026-12-22 from window 1 (`data/raw/m7-window1/`,
  `data/derived/m7-window1/window1.md`), before any done-test run: `1,2,64,64` (one row
  group × two panels) had the least GEMM time for one 1.7B layer at T = 1 and
  T = 4 for both quants (0.8–2.8 % less than the old default `2,1,64,64` at
  T = 4) and the fastest pp512 smoke at T = 4 (Q8_0 70.3 vs 67.6 tok/s, Q4_0
  67.6 vs 67.1). Those smoke medians are of two repetitions, and the old
  default's first Q8_0 repetition was slow (65.9 then 69.3 tok/s): between
  steady repetitions the Q8_0 gain is about 1.3 %, not 4 %. The choice rests
  on the microbenchmark, whose five samples per cell mostly agree within
  0.5 %. The larger NC/KC settings swept on the gate/up and down
  shapes were within 2 % and were not measured on every layer shape, so the
  default keeps 64,64.*
  *Changed 2026-12-25 on branch `q4-kernel`, after campaign v2: `1,2,128,128`,
  measured on every 1.7B layer shape and in pp512
  ([prefill-q4-plan.md](prefill-q4-plan.md), second series). Everything
  published so far was measured with 64,64.*
- **Decode no-regression.** `m7-decode`: 1.7B Q4_0 and Q8_0 tg128, N = 5,
  T = 1–4, on the M7 binary with the M6 arguments (`--fuse all`), each
  compared with the same M6 engine (`pinfer` in `m6-decode`, `pinfer-q8` in
  `m6-q8`) at the same T with §7's rule: a regression is a CI below 1.0 and
  ≥ 3 % down.
- **Accuracy.** Prefill outputs are bit-identical by construction, so the
  M4 gates (§6) are re-run and the KLD logs are byte-compared with M6's.
- **Layout vs backing (M6 open finding).** `--repack-backing file:DIR` moves
  the repacked weights into a read-only mapping of a file on ext4 (same
  bytes, the name removed once mapped); `pinfer gemv --layout packed|stored
  --mem anon|file:DIR` crosses layout and backing for the GEMV. Window 1
  runs both; they explain or narrow the T ≥ 3 gap and are not a gate.
- **Profiler.** The prefill forward pass is timed per op as decode is (§7),
  one report "token" per forward call, with the new op `quantize_panels`.
- **Window 1** (A76 unit tests, GEMM sweep, GEMV 2 × 2, backing A/B, pp512
  smoke, prefill profile, llama.cpp probe) is a pre-screen, not a result.

## 9. M9: results campaign v1 (2026-12-23)

Written before any M9 data. §1–4 apply unchanged: the same gates (75 °C,
throttle bits, 2.35 GHz), CPU sets, claim words and bootstrap, except that the
bootstrap's seed is 20270305 with a checksum of the two cells compared, so that a
ratio does not depend on which tables are printed before it.

- **Matrix.** Three engine builds (pinfer, llama.cpp b13385 OpenMP and
  pthread) × Qwen3-0.6B/1.7B × Q8_0/Q4_0 × T = 1–4, N = 10. It needs about 15 h,
  so it is split into four blocks, most important first. Each block is a campaign
  of its own, interleaved, with its own ceilings:

  | Block | Spec | Cells | Runs | Estimate |
  |---|---|---|---|---|
  | A | `results-v1a.toml` | 1.7B, pp512 + tg128 | 240 | 4.8 h |
  | B | `results-v1b.toml` | 0.6B, pp512 + tg128 | 240 | 2.3 h |
  | C | `results-v1c-d2048.toml` | 1.7B, tg128@d2048 | 240 | over 6 h |
  | D | `results-v1d-d2048.toml` | 0.6B, tg128@d2048 | 240 | over 3 h |

  A and B are frozen with this section. C and D are drafts until
  `pilot-m9-d2048` has shown the time and temperature of such runs. PLAN.md's D4
  is met only when all four are complete. No cell and no N is dropped to save
  time: a block that doesn't fit moves to another day. Ratios are always within
  one block, so blocks from different boots are never compared by a ratio.
- **The d2048 pilot failed (2026-12-24).** `pilot-m9-d2048`: 10 of 16 attempts
  valid. All six pinfer runs at T = 4 broke the 75 °C gate (highest 78.2 °C), with
  the fan at full speed, the clock at 2.4 GHz and the throttle word 0x0. The other
  ten cells passed, the hottest at 73.8 °C. Blocks C and D are postponed, as the
  next rule says, and stay drafts. No gate, cell or N was changed.
- **What a d2048 failure means.** If `pilot-m9-d2048` breaks a heat, throttle or
  clock gate, blocks C and D are postponed. A and B are not affected. It runs
  last, because it could leave a sticky throttle bit.
- **tg128@d2048** is llama-bench's `-n 128 -d 2048`: 128 tokens decoded from a
  cache already holding 2048. Filling the cache is not timed, but the gates cover
  the whole process, so its heat counts. A spec holds tests of one depth only,
  since llama-bench runs every test at every depth it is given.
- **Before the campaign.** The throttle word must read 0x0. A sticky bit left by
  earlier work would hide a new one from gate 2, so the Pi is rebooted once if
  any is set. `pi/m9-chain.sh` checks this before every session and never reboots. The
  runner ends a results session as soon as a sticky bit is set.
- **Pilot.** `pilot-m9` runs the hottest cells (1.7B, T = 3 and 4) once at the
  campaign's gates. One run with a temperature, throttle or clock reason, and
  no block starts. This also holds for a block queued later without the pilot stage:
  the chain reads the pilot's records and refuses.
- **Sessions.** At most 170 minutes, resumed by run id (§3). The runner's
  `--stop-by` ends a session earlier so that it leaves the Pi on time, end
  ceilings included; it changes how many runs a session holds, never which. The
  runner plans to be done 4 minutes before the stop time and is ended by a signal
  at it; ceilings cut off that way count as missing. No session starts with under
  15 minutes left. The sha256 of every engine binary
  is recorded per session, and a session with other binaries is refused. A
  block is begun only if the slot can hold all of it, so that its sessions belong
  to one boot; if they do not, the report says so. More than 10 % invalid
  attempts in a block stops the chain, and the report then says that the matrix
  does not meet D4.
- **Ratios.** pinfer is compared with the llama.cpp build that has the higher
  median in that cell: at the same T, and with each engine at its best T. Both
  are published. The best T is picked from the same data, which the CI does not
  include. llama.cpp's 1.7B Q8_0 pp512 falls from T = 3 to T = 4 (§8), so its
  T = 4 ratio is never given without the best-T one.
- **Share of the ceiling.** The ceilings are the medians of `membw` read at the
  largest size and `peakops` SDOT over the session starts and ends of the cell's
  own block.
  - Decode: tok/s × weight bytes per token (the file less the embedding) / read
    bandwidth at the same T. This replaces §5's 14.3 GB/s: that figure assumes
    that the 0.6B file ties its output head to the embedding, but the file has a
    separate output matrix. Without the embedding, the same speed is 11.4 GB/s,
    so `membw` is the higher of the two, which is the one §5 asks for.
    Note (2026-12-23, after the data; the definition is unchanged): the file also
    holds about 6 MB of tokenizer and header that a token does not read, so these
    shares are slightly too high. Counting tensors only, 0.6B Q4_0 falls by about
    2 points and the other models by about 1 or less. Both engines are affected
    equally, so no ratio changes.
  - Prefill: tok/s × 2 × the layers' matrix weights / SDOT peak at the same T
    (T × the one-core peak where a T was not measured). Attention, the norms and
    the last token's head are not counted.
- **Per-op profile** (`pi/m9-extras.sh prof`): the `prof` build, pp512 and
  tg128, all four models, T = 1–4, one repetition. It explains pinfer's time; its
  speeds are never compared with llama.cpp's.
- **Load time** (`pi/m9-extras.sh load`): wall time from process start to the end
  of a one-token prompt without warm-up, T = 4, for pinfer and the OpenMP
  llama.cpp build, five rounds with the engines alternating. Warm: the file was
  just read in full. Cold: its page-cache pages were dropped first
  (`dd iflag=nocache count=0`); `m9-cached.py` (mincore) records what was still cached. It
  includes one token's forward pass for both engines.
- **Publication.** `harness/report.py` writes the README table,
  `docs/RESULTS.md`, `docs/ROOFLINE.md` and the figure from `data/raw/` alone.
  `claims.toml` lists every measured number in the README's prose. The `claims`
  CI job recomputes all of it and fails on any difference.

## 10. M9 again on a faster build: campaign v2 (2026-12-24)

Written before any v2 data. The user decided on 2026-12-24 to fix pinfer's
single-threaded attention during generation first, and then to repeat all of M9 on
that build. Everything in §9 applies unless it is changed here.

- **Why.** A and B were measured on a build whose generated tokens ran attention
  on one thread. They stay in the repository as the "before" numbers. v1 and v2
  are different days and builds, so no ratio is ever taken between them.
- **Blocks.** A, B and both pilots are frozen with this section; the chain
  starts A and B only after a clean `pilot-v2`. C and D stay drafts until
  `pilot-v2-d2048` is clean. Every block has its own ceilings.

  | Block | Spec | Cells | Runs | Estimate |
  |---|---|---|---|---|
  | A | `results-v2a.toml` | 1.7B, pp512 + tg128, T = 1–4 | 240 | 5 h |
  | B | `results-v2b.toml` | 0.6B, pp512 + tg128, T = 1–4 | 240 | 2.3 h |
  | C | `results-v2c-d2048.toml` | 1.7B, tg128@d2048, T = 1–3 | 180 | 7.8–8.5 h |
  | D | `results-v2d-d2048.toml` | 0.6B, tg128@d2048, T = 1–3 | 180 | 5–5.5 h |

  A and B are v1's real times. C and D are computed from v1's speeds and the
  T = 3 runs of `pilot-m9-d2048`; the times at T = 1 and 2 are not measured.
- **No T = 4 at depth 2048.** This was decided after `pilot-m9-d2048`, in which
  pinfer broke the 75 °C gate in all six attempts at T = 4. An exploratory run of
  a build with a faster prefill still reached 78–79 °C. The report says "too hot
  at T = 4" for pinfer. It also says that llama.cpp's own T = 4 runs passed the
  pilot and were faster than its T = 3 runs for Q4_0 (one run each), so "best T"
  at depth 2048 means the best of T = 1–3 and favours pinfer. PLAN.md's D4 as
  first written (T = 1–4 everywhere) is therefore not met by v2.
  Correction (2026-12-24, before any d2048 data of v2; no rule changes): in that
  pilot llama.cpp was faster at T = 4 than at T = 3 for Q8_0 too, by about 8–9 %,
  against 12–13 % for Q4_0 (one run per build).
- **Pilots.** `pilot-v2` (1.7B, T = 4, pp512 + tg128) decides on A and B, and
  `pilot-v2-d2048` (1.7B, T = 3) on C and D. Each has three rounds, 18 runs,
  because the margins are thin: v1's hottest run in A reached 73.25 °C, and at
  depth 2048 T = 3 peaked at 73.8 °C. The rule is §9's: one heat, throttle or
  clock reason and the blocks don't start.
- **Outcome of the pilots (2026-12-25).** `pilot-v2`: 18 of 18 runs valid, the
  hottest at 72.7 °C. `pilot-v2-d2048`: 18 of 18 valid, no heat, throttle or
  clock reason, the hottest at 73.8 °C. C and D are therefore frozen, before any
  of their runs, with their cells, N and gates as drafted. The pilot took 118 s
  per run at T = 3, cooling included, which leaves the estimates above as they
  are. D is booked for a slot of 8 h and C for one of 9 h, so that each slot
  can hold its whole block.
- **Cool start.** Unchanged: a run starts at 55 °C or less, after at most ten
  minutes of waiting. All 240 runs of v1's block A passed with it.
- **Build.** The engine of commit e6d05ac (unchanged up to 0814476). On the Pi its
  output on 1–4 threads is byte-identical to v1's binary for all four models
  (`docs/prefill-ab.md`: prompts of 300 and 37 tokens, 8 generated). Its generation at
  depth 2048 and T = 3 was 2.0–3.2× as fast as v1's in that exploratory test, so
  the estimates above are upper bounds for pinfer's share.
- **Binaries** go to `~/pi-infer/m9v2`; v1's stay in `~/pi-infer/m9`.

## 11. M9 on engine v3: campaign v3 (2026-12-25)

Written before any v3 data. On 2026-12-25 the user decided to wait for a new
build before measuring depth 2048, and to repeat blocks A and B on it. §9 and
§10 apply unless something is changed here.

- **Build.** Branch `engine-v3`, commit 891e21e: campaign v2's engine plus two
  changes that keep every output bit:
  the KV cache laid out per head (`kv-layout`), and the prefill kernel without
  integer-to-float conversions, with blocking 1,2,128,128 (`q4-kernel`,
  [prefill-q4-plan.md](prefill-q4-plan.md)). Exploratory tests chose both. Their
  speeds are not results and are not quoted next to campaign numbers.
- **Output check first.** The chain's `check` stage runs the unit tests on the
  Pi and compares the installed binary's logits, layer outputs and greedy tokens
  on 1, 2, 3 and 4 threads with v2's binary on one thread, for all four models.
  All 16 comparisons must be byte-identical. Otherwise no campaign starts, not
  even a pilot. The check is tied to the binary's sha256, so another build needs
  its own.
  It passed on 2026-12-25. Its command, `pinfer dump`, runs without the decode
  fusions that the campaign uses, so a second check with `--fuse all`
  (`pi/m9-fused-check.sh`) followed on the same day, before the first pilot: the
  whole vocabulary's log-probabilities at 149 positions of a 300-token prompt,
  one token at a time, on 1–4 threads, and 32 greedy tokens after a 2040-token
  prompt on 3 threads. All 20 comparisons with v2's binary are identical. The
  first try of the long part was cut off by the script's own limit of 77.5 °C,
  because its runs could start at up to 60 °C; the repeat started them at up to
  52 °C, with the same limit. Logs: `data/raw/m9v3-extras/`.
- **Frozen with this section:** `pilot-v3`, A, B and `pilot-v3-d2048`. C and D
  stay drafts until `pilot-v3-d2048` is clean; the queue script refuses drafts.
- **Blocks, cells, N, gates, statistics, cool start: as in v2.** Only the names,
  the binary's path and the order seeds differ.

  | Block | Spec | Cells | Runs | Time |
  |---|---|---|---|---|
  | A | `results-v3a.toml` | 1.7B, pp512 + tg128, T = 1–4 | 240 | 4.7 h in v2 |
  | B | `results-v3b.toml` | 0.6B, pp512 + tg128, T = 1–4 | 240 | 1.8 h in v2 |
  | C | `results-v3c-d2048.toml` | 1.7B, tg128@d2048, T = 1–3 | 180 | up to 8.5 h, estimated |
  | D | `results-v3d-d2048.toml` | 0.6B, tg128@d2048, T = 1–3 | 180 | up to 5.5 h, estimated |

- **Pilots.** `pilot-v3` decides on A and B, `pilot-v3-d2048` on C and D, each
  with 18 runs and §9's rule: one heat, throttle or clock reason and the blocks
  don't start. The margin at depth 2048 is thin: v2's pilot peaked at 73.8 °C,
  and in the exploratory test of the cache layout (starts at up to 57 °C) the
  1.7B runs at T = 3 averaged 0.2–0.6 °C more than without it, the hottest at
  74.35 °C.
- **If `pilot-v3-d2048` fails,** C and D are not run as they are, and the 75 °C
  gate doesn't move. What happens then (T = 1–2 only, or no depth-2048 numbers)
  is the user's decision, taken and written here before any run of C or D.
- **The decision: T = 1–2 if it fails on heat** (the user's, 2026-12-26 01:30
  IST, with block A running and `pilot-v3-d2048` not started). If that pilot has
  a run with a heat reason (`temp_max` or `start_temp`), C and D run with T = 1
  and 2 only, for every engine and both quants: 120 runs each. Gates, N, order
  seeds and everything else stay. T = 3 at depth 2048 then has no numbers, and
  the report says why. If the pilot has a throttle or clock reason, with or
  without a heat reason, neither block runs. T = 2 gets no pilot of its own: the
  gates judge every run, and more than 10 % invalid attempts end a block.
- **Outcome of the pilots (2026-12-26).** `pilot-v3`: 18 of 18 runs valid, the
  hottest at 73.8 °C. `pilot-v3-d2048`: 18 of 18 valid, no heat, throttle or
  clock reason, the hottest at 73.25 °C. C and D are therefore frozen, before any
  of their runs, with their cells (T = 1–3), N and gates as drafted; the T = 1–2
  rule above is not needed. At the speeds of A and B, D takes about 3 h and C
  about 6 h, so the slots of 8 h and 9 h hold them.
- **Extra test E: llama.cpp with flash attention off** (the user's yes,
  2026-12-26; written after block D and before any run of C or E). In A to D
  llama.cpp runs with `-fa on`, its default on the CPU. Block D showed that after
  a 2048-token prompt most of its time per token goes into attention over the
  cache, so the setting could matter there, and it was never measured.
  - Spec `results-v3e-fa-d2048.toml`: llama.cpp's pthread build with `-fa on` and
    with `-fa off`, and pinfer; all four models, tg128@d2048, T = 3, N = 5,
    interleaved: 60 runs, about 90 min (an estimate). Gates, cool start and CPU
    set are those of C and D. pinfer is in it because no ratio is taken between
    campaigns.
  - Why these cells: in block D, T = 3 was the fastest of T = 1–3 for both
    engines, and there the two llama.cpp builds differ by less than 1 %. N = 5
    is enough for a yes or no at the 3 % rule, not for a table entry.
  - It runs after C, and only if C is complete. It changes nothing in A to D. No
    pilot: the gates judge every run, and more than 10 % invalid attempts end it.
    Unless all 60 runs are valid, no number of it is published, and the report says
    that the setting was not measured.
  - Read per model and format, with §9's gain rule (3 % and a 95 % interval that
    excludes 1): `-fa off` against `-fa on`, and pinfer against `-fa off`.
  - If `-fa off` is faster in a cell, the README and the write-up give pinfer's
    ratio against it from this test wherever they give that cell's ratio from C or
    D, and a headline uses the smaller of the two. If it is not, one sentence says
    so. Either way both ratios of all four cells go into RESULTS.md.
  - Not answered by it: other thread counts, the OpenMP build, and `-fa off` for
    the prompt or without a long prompt.
  - How it is computed (added 2026-12-26, before any run of C or E):
    `harness/analysis/fa_test.py` applies these rules, and `report.py` calls it for
    that section of RESULTS.md only; no other table reads the campaign (the spec's
    comment, written earlier, says that `report.py` doesn't read it at all). A run
    also has to show the setting in llama-bench's own output (`flash_attn` 1 or 0).
- **Extra tests F and G: flash attention off for short prompts** (the user's yes,
  2026-12-27; written after E and before any run of F or G). E found llama.cpp
  1.48 to 2.14 times as fast after 2048 tokens with `-fa off`. That saved 98 to
  100 ms per token on three threads. If the saving grows evenly with the prompt,
  it is a few ms per token in tg128, and pinfer's leads there are only 3 to 5 %.
  So the comparison with llama.cpp's default may flatter pinfer there too.
  - Specs `results-v3f-fa-tg128.toml` (T = 1, 2) and `results-v3g-fa-pp512.toml`
    (T = 3, 4): the engines, models, gates and N = 5 of E, 120 runs each. F runs
    first. The pace of A and B gives 2 to 2.6 h for both.
  - Why these thread counts: in A and B every engine's best tg128 speed was at
    T = 1 or 2 and its best pp512 speed at T = 3 or 4. `-fa off` could have its
    best speed elsewhere; then this test understates it, and the report says that
    only these were measured. One llama.cpp build is enough: at these thread
    counts the two builds differ by less than 1 % in A and B.
  - No pilot: A and B ran the same tests at T = 1 to 4 with the hottest valid run
    at 73.8 °C. The gates judge every run, and more than 10 % invalid attempts end
    a test. Each test stands alone: unless all its 120 runs are valid, no number of
    it is published, and the report says that it was not measured.
  - Read per model and test: every engine at its own fastest thread count, `-fa
    off` against `-fa on`, and pinfer against `-fa off`.
  - Stricter than E: `-fa off` counts as faster as soon as the whole 95 % interval
    of off / on lies above 1, also below §9's 3 %, because a gain of 2 % can already
    decide whether pinfer leads. In such a cell the README and the write-up give
    pinfer's ratio against `-fa off` wherever they give that cell's ratio from A or
    B, a headline uses the smaller of the two, and the words (faster, parity,
    slower) are those of the smaller one. In the other cells one sentence says that
    the setting doesn't help. Every ratio goes into RESULTS.md either way.
  - Not answered: other thread counts, the OpenMP build with `-fa off`, prompt
    lengths between 128 and 2048, and T = 4 after a long prompt.
  - *Outcome (2026-12-28).* All 240 runs are valid. `-fa off` is slower in all
    eight cells, so no cell needs a second ratio. The saving expected above, a few
    ms per token in tg128, did not appear.
  - *Not planned: a repeat of A and B.* F and G also hold pinfer against llama.cpp's
    default (N = 5, pthread build only). Those ratios differ from A's and B's by up
    to 0.05, more than the intervals suggest. Qwen3-1.7B Q8_0 tg128 comes out at
    1.003 [1.000, 1.005] instead of 1.034 [1.016, 1.039], so the README and the
    write-up say so next to the 1.03. A and B stay the published campaign.
    The shift isn't even: with one thread both engines generate about as fast as in
    A, with two threads both are faster in F, which makes two threads llama.cpp's
    best count for that model. The ceilings fit this. Memory read by one core is as
    fast as in A, by two to four cores about 1 to 4 % faster. The cause is unknown.
  - *Disturbance during F and G.* From 2026-12-27 20:04 UTC on, the Pi's Wi-Fi driver
    logged ten errors every 11 s or so (`brcmf_set_channel … reason -52`), and the
    kernel also sends them to its 115200-baud serial console. In A to E no such line
    falls into a run. In F and G about one per second does, equally often for all
    three engines (0.94 to 1.01). Another project on the same Pi measured that each line keeps
    one core busy for about 21.7 ms, so that is about 2 % of one core, in every
    engine's runs alike. Off and on differ by 4 to 54 %, so the readings don't
    depend on it. The speeds of F and G may be up to about 2 % low.
- **Profile of llama.cpp** (the user's yes; 2026-12-27, after E). For the write-up's
  section 9 only: which functions take the time that a 2048-token prompt adds.
  `pi/m9-llama-profile.sh` samples the pthread build at T = 3 while it generates,
  one run per case, outside the gates above, so it gives shares and never a speed.
  `harness/llama_profile.py` evaluates it. Eleven of its twelve cases ran; Qwen3-1.7B
  Q4_0 with `-fa off` was left out for lack of time and isn't used.
- **What is published.** v3 replaces v2 in the README and RESULTS.md only once A
  and B are complete; until then v2 stays. v1 and v2 remain in the repository as
  earlier builds. No ratio is ever taken between campaigns.
- **Share of the ceiling at depth 2048** (added 2026-12-25, before any v3 data).
  §9 counts weight bytes only. After a 2048-token prompt a generated token also
  reads the whole KV cache, so there the bytes per token are the weights plus
  2 × 28 layers × 8 KV heads × 128 × 2 bytes × 2112 positions (the mean depth of
  the 128 tokens) = 242 MB, as PLAN §4.2 defines it. Both engines keep the cache
  in f16, so the same number is added for both and no ratio changes. For tg128
  from an empty cache the KV part averages 7 MB per token, 2.2 % of the weight
  bytes for 0.6B Q4_0 and less for the others; it stays left out, as in §9.
- **C and D of v2 were never run.** Their specs stay in the repository, frozen
  and unused: no data was discarded.
- **Binaries** go to `~/pi-infer/m9v3`; v1's and v2's stay where they are.

## 12. The next engine version's prompt speed: campaign v4p (2026-12-28)

Written before any v4p data; the user approved the campaign on 2026-12-28. It
measures one change: fused multiply-add in the f32 kernels
([fast-math.md](fast-math.md)), which the engine on `main` has since 190508b.
The reasons and the way it is started are in [campaign-v4p.md](campaign-v4p.md).
Everything not named here is as in §11.

- **Frozen with this section:** `pilot-v4p`, `results-v4p-day1` and
  `results-v4p-day2`. Only pp512 is measured. Generation speeds stay those of
  891e21e (§11), and the report says that they were not measured again.
- **Engines:** pinfer 891e21e (`~/pi-infer/m9v3`, v3's own file, checked by its
  sha256), pinfer 190508b (`~/pi-infer/m9v4`), and both llama.cpp builds with
  v3's settings, flash attention on.
- **Cells:** 0.6B and 1.7B, Q8_0 and Q4_0, T = 3 and 4, five rounds a day on two
  days: 320 runs. The days start at least 12 h apart. A day whose runs span more
  than 14 h is not evaluated.
- **Before the pilot:** the Pi's logits and greedy tokens on 1 to 4 threads are
  byte-identical to the laptop's for the same commit, for all four models (16 of
  16). §11's comparison with the previous binary can't be used, because the last
  digits change on purpose.
- **Before each day:** throttle word 0x0, and fewer than 30 kernel log lines in
  the last five minutes. The lines logged during the runs are reported.
- **Pilot:** 1.7B at T = 4 on both pinfer builds, 24 runs. One heat, throttle or
  clock reason and no day starts. What follows is the user's decision, written
  here before any further run. Pilot numbers are never reported as results.
- **Ratios:** medians inside one day. Each pinfer build is taken at the thread
  count, and llama.cpp at the build and thread count, that is fastest over both
  days together, so that both days compare the same thing. The published ratio is
  the geometric mean of the two days' ratios, with a 95 % bootstrap interval that
  resamples runs inside each day. Both days' ratios are printed beside it.
- **Words:** "faster" and "slower" need the 3 % of §4 and an interval without 1,
  and both days on their own on the same side of 1. If the two days' ratios
  differ by more than 3 %, the report says so and makes no claim for that cell.
- **Validity:** an invalid run is repeated as in §2. Unless both days are complete
  with all 320 runs valid, at most 10 % of each day's attempts invalid, and the
  same engine files on both days, no number is published.
- **Reported with it, whatever the outcome:** fused multiply-add failed accuracy
  gate G1 for 1.7B Q8_0 on one token (1.178, limit 1.05), and passed both
  full-text checks.
- `harness/analysis/v4_prompt.py` applies these rules. It was committed with its
  tests before any run.

## 13. The engine on `main`, generation speed: campaign v4g (2026-12-30)

Written before any v4g data; the user approved the campaign on 2026-12-30. It
measures what §12 left out: tg128 and tg128@d2048 with the engine on `main`
(190508b). The reasons and the way it is started are in
[campaign-v4g.md](campaign-v4g.md). Everything not named here is as in §12: two
days, ratios inside one day, the words, the quiet kernel log, throttle word 0x0.

- **Frozen with this section:** `pilot-v4g`, `results-v4g-day1-tg128`,
  `results-v4g-day1-d2048`, `results-v4g-day2-tg128`, `results-v4g-day2-d2048`.
- **Files:** the pinfer builds and llama.cpp builds that v4p measured, compared
  by sha256. The evaluation refuses others, because the README shows both
  campaigns as one engine.
- **Cells:** 0.6B and 1.7B, Q8_0 and Q4_0, five rounds a day on two days.

  | Part | Threads | Engines | Runs a day |
  |---|---|---|---|
  | tg128 | 1, 2 | pinfer 891e21e and 190508b, llama.cpp OpenMP and pthread | 160 |
  | tg128@d2048 | 3 | pinfer 891e21e and 190508b, llama.cpp pthread with flash attention on and off | 80 |

  The thread counts are those where §11's campaign found every engine's best
  speed. Others are not measured, and the report says so.
- **A day** is both parts, tg128 first. §12's 12 h between the days and 14 h
  inside one count from the first to the last run of both parts together.
- **Before the pilot:** §12's 16 comparisons with the laptop, which this build
  has passed, ran without the decode fusions. So generation with `--fuse all` is
  compared with `--fuse none` of the same file: all log-probabilities one token
  at a time on 1 to 4 threads, and 32 greedy tokens after a long prompt. All 20
  comparisons must be identical (`pi/v4-check.sh fused`).
- **Pilot:** tg128@d2048 on 3 threads, 1.7B, both pinfer builds, 12 runs, with
  §12's rule: one heat, throttle or clock reason and no day starts.
- **Up to five attempts per run in tg128@d2048**, instead of §2's three. In
  §11's test E, llama.cpp without flash attention on 1.7B Q8_0 peaked at a median
  of 74.9 °C, and one of its six attempts was invalid at 75.5 °C. One run that
  fails three times would void all 480. No gate moves: a run at 75 °C or more
  stays invalid, and more than 10 % invalid attempts still end a part.
- **Ratios after the long prompt:** pinfer against llama.cpp's default, flash
  attention on, and against flash attention off, always given together, because
  §11 found llama.cpp faster there without it. The claim is the smaller lead.
- **Validity:** unless all 480 runs are valid, no number of either part is
  published, and the README keeps §11's.
- **What is replaced:** if they are valid, the README's table shows 190508b
  only: pp512 from v4p, both generation tests from v4g, whatever comes out. No
  row is picked by its result. A cell whose days differ by more than 3 % is
  shown with those words. RESULTS.md keeps §11's tables beside it.
- `harness/analysis/v4_generation.py` applies these rules. It was committed with
  its tests before any run.

**Changed on 2026-12-31, 02:47 IST, during day 1 and before any speed of
this campaign had been read:** day 2 follows day 1 directly, in a session of its
own. §12's 12 h between the days no longer apply to v4g. The user decided this.

- **What is lost:** the 12 h were there because earlier campaigns differed by up
  to 3 % between days. Two sessions in a row share the boot and much the same room
  temperature, so they can miss such a shift. Agreement between them is
  weaker evidence than campaign v4p's, and the README and RESULTS.md say so beside
  the numbers.
- **What stays:** everything else, with the specs unedited: 480 valid runs or no
  number, both days needed for a claim, the 3 % rule, at most 14 h per day, the
  gates, the attempts, and that the README's table changes whatever comes out.
- **No choice by result:** these two sessions are the campaign. A later session on
  another day would be a new campaign with rules of its own.
