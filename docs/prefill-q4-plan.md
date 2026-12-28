# Faster 4-bit prompts: why pinfer is behind, and a plan (2026-12-24)

Written as a plan before any code; what was built since is in the last section. Measured inputs: `data/derived/m7-window1/window1.md` (kernel sweep, older build) and the per-operation profile in [ROOFLINE.md](ROOFLINE.md) (the build of results campaign v2). Projections are arithmetic, not results. The plan was not to put any of this into M9. It was then built and measured in time, and is part of results campaign v3's build ([METHOD.md](METHOD.md), section 11).

## Finding

**pinfer's 4-bit kernel isn't unusually slow. It runs at nearly the speed of its 8-bit kernel, and llama.cpp's 4-bit kernel is much better than llama.cpp's own 8-bit one.**

pp512, Qwen3-1.7B, each engine at its best thread count, tokens per second (`results-v2a`):

| | Q8_0 | Q4_0 |
|---|---|---|
| pinfer | 85.2 | 80.9 |
| llama.cpp | 59.0 | 94.7 |

The source of b13385 shows why the second row differs. `ggml_gemm_q4_0_4x4_q8_0` is hand-scheduled assembly that does 16 tokens per pass over the weights. `ggml_gemm_q8_0_4x4_q8_0` is a plain intrinsics loop that does 4. (That this explains the whole difference is an inference; llama.cpp's operations weren't profiled.)

So the target is the kernel both formats share in pinfer, `gemm.rs`, and a better one helps both.

## Where the kernel's time goes

The SDOT peak assumes that the two vector pipes do nothing but SDOT. The kernel also has to turn each block's integer sum into a float and add it up. Vector operations per accumulator (4 rows × 1 token) and 32-element block:

| | pinfer now | llama.cpp Q4_0 | step 1 below | step 3 below |
|---|---|---|---|---|
| SDOT | 8 | 8 | 8 | 8 |
| start value of the integer sum | 1 | 1 | 1 | 1 |
| integer to float | 2 (`scvtf`) | 2 (`scvtf`) | 1 (`fsub`) | 1 (`fsub`) |
| scale and add | 3 (`fmul`, `fmul`, `fadd`) | 2 (`fmul`, `fmla`) | 3 | 2 |
| **total** | **14** | **13** | **13** | **12** |
| **most it can reach of the SDOT peak** | **57 %** | **62 %** | **62 %** | **67 %** |

Smaller costs (widening the fp16 scales, unpacking) are left out. pinfer's kernel measures 51 % for Q4_0 and 54 % for Q8_0 (2048 × 2048, one thread), so it's already close to its own limit. Other tile shapes can't fix that, which agrees with M7's sweep: the best shapes were within 2 % of each other. The cost around the loop is a different matter: see "What was built" below.

**Source of the costs.** `scvtf` on four lanes counts as two operations, both on pipe V0, in LLVM's scheduling model for the Neoverse N1 (`AArch64SchedNeoverseN1.td`). The N1 is taken here as a stand-in for the A76. Arm's own A76 and N1 guides couldn't be opened (404), and the LLVM file has no SDOT entry. Step 0 therefore measures these costs before anything is built on them.

## Plan

**Step 0: check the costs on the Pi (a few minutes).** Add `scvtf`, `fsub`, `fcvtl` and SDOT with a mixed-in `scvtf` to `tools/peakops`. If `scvtf` turns out to cost one operation, step 1 gains nothing: skip it.

**Step 1: convert to float without `scvtf`. Same output bits.** Start each integer sum at `0x4B400000` instead of 0. Read as a float, the finished register then holds 12582912 + sum, and one `fsub` of 12582912 gives the sum. This is exact while the sum stays below 2²² in size. The largest possible sum is 32 × 128 × 127 = 520,192, and that holds for Q4_0 too, because its weights are stored times 16. Checked with NumPy: all 1,040,385 values from −520,192 to 520,192 give the same 32 bits as an ordinary conversion. Existing NEON-against-scalar tests cover the kernel; add one with extreme inputs (weights −128, activations ±127).

**Step 2: close the gap between Q4_0 and Q8_0 (51 % against 54 %). Same output bits.** The causes aren't known. Time `unpack_q4` apart from the tile first. Candidates:
- Unpack for more tokens at once (`nc` 128 instead of 64), so that each unpacked strip is used twice as often.
- Unpack inside the first tile, as llama.cpp does, instead of storing the strip and loading it again.
- Widen the fp16 weight scales once per strip, not once per tile. This helps Q8_0 too.

**Step 3: fused multiply-add. Changes output bits, so it's the user's decision.** `fmla` replaces `fmul` + `fadd`. llama.cpp does the same. pinfer currently promises output identical to ggml's scalar code, and the batch path identical to the one-token path; both the decode and prompt kernels would have to change together, and M4's accuracy gates and M8's perplexity comparison would have to run again. Do it only if steps 1 and 2 leave a gap that matters.

## What it could give

Qwen3-1.7B Q4_0, pp512, T=4. The profile of the campaign's build gives 6297 ms for the prompt: 4836 ms of matrix products, at 49 % of the SDOT peak, and 1461 ms of everything else. llama.cpp needed 5408 ms for everything (512 tokens at 94.7 tok/s). Assuming that the kernel reaches 95 % of its limit and the rest stays as it is:

| | Share of SDOT peak | Matrix products | Whole prompt |
|---|---|---|---|
| build of campaign v2 | 49 % | 4.8 s | 6.3 s |
| after steps 1 and 2 | 58 % | about 4.1 s | about 5.5 s |
| after step 3 | 63 % | about 3.7 s | about 5.2 s |

So steps 1 and 2 could close most of the gap, and step 3 could close it. The other steps took 2.7 s in the build before campaign v2 and now take 1.5 s; making them faster no longer helps as much as the kernel does.

## Rules for the measurement

- Steps 1 and 2 are judged by `pinfer gemm` (T = 1 and 4, both formats, the four 1.7B shapes) and then by an interleaved pp512 comparison of old and new binaries, under the gates of [METHOD.md](METHOD.md) §2.
- A step that gains less than 2 % on pp512 isn't kept: it adds code for nothing.
- Dumped logits must be byte-identical before and after steps 1 and 2, on the Pi, at T = 1 and 4.
- New speeds need a new campaign. They never replace M9's numbers.

## What was built (25 December, branch `q4-kernel`)

Exploratory test, not a campaign: the numbers here decide only whether the code is kept.

- **Step 0:** `peakops --kernel cost` times `scvtf`, `fcvtl`, `fsub`, `fmul` by lane, `fadd`, `mov` and `movi`.
- **Step 1:** done as planned. In the compiled 4 × 8 tile, the 8 `scvtf` per block became 8 additions, and nothing else in the loop changed.
- **Step 2, a cause the plan had missed.** In M7's sweep the speed depends strongly on the strip length `KC`: 39 % of the peak at 16 blocks, 46 % at 32 and 52 % at 64 (Q4_0, 6144 × 2048, one thread, 2 × 1 tile, `NC` = 128). A fit to that sweep (`harness/analysis/tile_call_cost.py`) puts about 260 (Q4_0) to 360 (Q8_0) cycles on every tile call, outside its loop. With a loop of 55 cycles per block and 64 blocks, that is 7 to 10 % of the time. Part of it was the copying of the sums between the output and a small array: 8 to 16 calls of `memcpy` with a length known only at run time. A full tile now reads and writes the output directly, with about 70 instructions outside the loop. How much of the cost this removes is what the test on the Pi will show.
- **Blocking 1,2,128,128** (longer strips, each unpacked strip used twice as often) needs no code. The test runs it next to the default.

The test is `pi/q4-ab.sh`, and `harness/q4_ab.py` applies the 2 % rule to its log.

### First series on the Pi (25 December, `data/raw/ab-q4/q4-ab-20261225T0153Z.log`)

- **Output:** all tests pass on the board, and the dumped logits of all four models are byte-identical to the campaign's build at T = 1 and 4 (8 of 8).
- **Costs (step 0):** one core completes 2.0 SDOT per cycle but only 0.5 `scvtf` or `fcvtl`, against 2.0 `fsub` or `fadd`. So `scvtf` costs what the plan assumed.
- **Matrix products alone:** the share of the SDOT peak rises by 1.4 to 2.1 points for Q4_0 (T = 1 and 4), and changes by −0.1 to 1.7 points for Q8_0; with blocking 1,2,128,128 by 1.8 to 3.7 and 0.8 to 1.8 points.
- **pp512 at T = 4:** 21 of the 54 runs broke the 75 °C gate and don't count, so some comparisons have only 0 to 2 pairs left. The cause is the test's own rule: it let a run start at 60 °C, and the campaigns start at 55 °C.

**Decided before the second series:** pp512 is repeated in full with a start at 55 °C or less. Nothing else changes: the same binaries, order, six rounds, 75 °C gate and 2 % rule. The second series replaces the first for every version, including `new`, which passed the first one narrowly (1.025×).

### Second series (25 December, `data/raw/ab-q4/q4-ab-20261225T0235Z.log`): both changes stay

All 54 runs count; the hottest reached 73.3 °C. pp512 at T = 4, as a ratio to campaign v2's build in the same round (geometric mean of six rounds, 95 % interval):

| Model | new kernel | new kernel, blocking 1,2,128,128 |
|---|---|---|
| 1.7B Q4_0 | 1.030 [1.019, 1.041] | **1.054 [1.043, 1.065]** |
| 1.7B Q8_0 | 1.006 [0.999, 1.014] | 1.026 [1.020, 1.032] |
| 0.6B Q4_0 | 1.020 [1.011, 1.029] | 1.035 [1.021, 1.050] |

- **The larger blocks were not covered by the first series' output check.** The script's comment said they were, but `dump` has no blocking option, so only the old default had been compared. They became the default in a build of their own (2284d13), whose tests pass on the board and whose dumps are byte-identical to the campaign's build for all four models at T = 1 and 4 (8 of 8, `q4-ab-20261225T0301Z.log`). `q4_ab.py` now asks for a binary's own dumps before it says KEEP.
- **Verdict:** both pass the 2 % rule with identical output. The branch's default is now `1,2,128,128`.
- **Against the forecast:** the gain is about 0.3 s of the 6.3 s prompt, where the table above hoped for 0.8 s. For Q4_0 the kernel reaches 50 to 53 % of the SDOT peak at T = 4, not 58 %. The conversion is gone from the loop, so the rest of the gap has another cause, which isn't known yet.
- **Not a published speed.** These are six rounds of one cell. A campaign of this build has run since (v3, 2026-12-26): its numbers are in README and RESULTS.
