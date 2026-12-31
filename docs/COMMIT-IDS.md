# Commit ids: original and in this repository

The project was developed in a private repository. Before publishing, on 29 December 2026, its history was rewritten once, to take personal notes out of old versions of the plan, a hardware address and a folder name out of the raw data, and the names of other projects out of a few scripts and texts. No measurement, engine code or rule was changed. Every commit kept its author, its dates and its place in the history.

Rewriting changes every commit id. The raw data, the frozen campaign specs, the generated results and the commit messages were written before that, and they keep the original ids. This table leads from an original id to the same commit here. For example, the engine measured in campaign v3 is `891e21e` in the data and `205b774` in this repository.

## Ids that files in this repository name

| Original id | Id in this repository | Date | Commit |
|---|---|---|---|
| `d0dc264ffa` | `9c2a6385c8` | 2026-12-19 | M1 (W2): ceilings tools, measurement wrapper, Pi-side campaign runner, baseline table |
| `4d2e09c6ab` | `24aa9c229b` | 2026-12-20 | M1: baseline-v1 spec with the temperature gate at 75 C |
| `534d386c63` | `b3cc69d7fc` | 2026-12-21 | pi/m6-chain.sh, m6-queue.sh: lock-gated start (15 min polls, latest start), budget from the real start |
| `dc9150a488` | `619443f487` | 2026-12-21 | pi/m6-chain.sh: log each stage's real rc, stop on an immediate stage failure, pre-flight check for the fan device and a stale benchmode state |
| `dd42b20202` | `1dae71285d` | 2026-12-22 | METHOD section 8: M7 rules (prefill GEMM and its flags, tiled attention, per-phase threads, pin order, done test at T=4 and best T, GEMM peak, tile choice from window 1, decode no-regression vs M6, accuracy, layout vs backing, profiler) |
| `2e76f4f112` | `77d33a40aa` | 2026-12-22 | harness/m7_verify.sh: the prefill GEMM and tiled attention (batch at the default, 1 and 4 threads) and the decode path must give M4's saved log-probability records byte for byte |
| `3c2ffd341a` | `bcea634e81` | 2026-12-22 | pi/m7-chain.sh: m7-prefill estimated at 110 min from window 1's pp512 timings (llama-bench's full warmup prompt, cool-downs); m7-queue.sh budget 180 min |
| `75717b8c06` | `02062d85db` | 2026-12-22 | METHOD section 8: the Q8_0 pp512 smoke gain of the chosen blocking is about 1.3 % between steady repetitions, not 4 % |
| `e69ffafc50` | `671c6d0bcf` | 2026-12-22 | m8-block.sh: a step is done only after a recorded clean exit (a killed llama-perplexity log already has 'Same top p' in its header); hash check on every start |
| `6e42d476a3` | `49cbf1ecf8` | 2026-12-23 | M9 extras: cached bytes read with mincore from Python, as the Pi has no fincore |
| `4125c316f8` | `cf85e0cb15` | 2026-12-23 | M9 chain (untested): stages for blocks C and D behind their own clean pilot, governor check in the pre-flight; the queue refuses draft specs |
| `de69472b90` | `7d1a33b5f7` | 2026-12-23 | Prefill: norms, RoPE, cache writes, residuals and SiLU run on all threads |
| `77bd1bffd2` | `ae9762018a` | 2026-12-23 | Prefill attention: widen each cached row once per tile, four queries per pass |
| `e6d05acc87` | `c2881ee25c` | 2026-12-24 | Generation: split attention over the KV heads instead of one chunk (same bits) |
| `0814476b66` | `30efe8cbb2` | 2026-12-24 | Generation at depth 2048 is 2.0-3.2x faster with split attention; output identical on 1-4 threads |
| `1ffff72d9b` | `d795661307` | 2026-12-24 | KV cache laid out per head: a head's keys and values are consecutive (same bits) |
| `bb27d995bb` | `7597af8bfe` | 2026-12-25 | GEMM: integer sums become floats by an add instead of scvtf (same bits); peakops --kernel cost times the loop's other instructions |
| `2284d13ba3` | `9164866f43` | 2026-12-25 | Prefill GEMM: blocking 1,2,128,128 by default (candidate; kept only if its dumps are identical on the Pi); A/B script compares dumps per binary and starts runs at 55 C |
| `891e21e410` | `205b774b41` | 2026-12-25 | Merge q4-kernel (3f28651) into kv-layout: one engine for the next campaign |
| `a2f0660077` | `f06fe8263f` | 2026-12-25 | Freeze campaign v3's pilots and blocks A and B on engine-v3 (891e21e); C and D stay drafts until the depth-2048 pilot is clean |
| `fd55b4353a` | `3b1d45732e` | 2026-12-25 | Fused multiply-add in the matrix and attention kernels (changes output bits; trial) |
| `981acd6456` | `f0c046b762` | 2026-12-25 | Vector exp for softmax and SiLU (changes output bits; trial) |
| `c5e10ff321` | `aca00bfdcb` | 2026-12-25 | vexp: test the NEON exp directly, the cut-offs as numbers, and the maximum at every place |
| `ea6f201bc8` | `2f5fc4dd4e` | 2026-12-26 | fast-math: full-text perplexity check, set up before any result |
| `9498e5c4b5` | `2a534a1381` | 2026-12-26 | M9 v3 data: blocks A and B complete (240/240 valid each), both pilots clean, profile and load logs; blocks C and D frozen |
| `cc5efbd814` | `99a10a96f7` | 2026-12-28 | README: the speeds belong to 891e21e; the engine since uses fused multiply-add |
| `2f47adcf3a` | `6f5b9be837` | 2026-12-28 | Merge m8-quality: outlier chunks checked on the laptop, prefill gap analysis |
| `190508b095` | `4ff73f2803` | 2026-12-28 | Merge fast-math-fused: the engine uses fused multiply-add (published speeds stay those of 891e21e) [skip ci] |

## Commits after publishing

Later work is carried over from the private repository commit by commit. The raw data and texts of these commits name the original ids too.

| Original id | Id in this repository | Date | Commit |
|---|---|---|---|
| `3c219ac4c0` | `8bd8c80f54` | 2026-12-29 | The test that reads every campaign file skips the output check's prompts (JSON) |
| `6aa1497733` | `0c43754405` | 2026-12-29 | Exploratory test: is llama.cpp's slowdown on four threads a matter of piece size? Plan, predictions, patch, spec and evaluation, before any run |
| `21dd4fb633` | `4b9fed43f8` | 2026-12-29 | Four-thread test of llama.cpp: 36 of 36 runs valid, all four predictions hold; the piece size causes the slowdown |
| `1a8b77a145` | `ef1399b336` | 2026-12-29 | README and article: why llama.cpp slows down on four threads, and how much of the 8-bit lead that explains [skip ci] |
| `12923cc44b` | `57086357ea` | 2026-12-30 | Proposal: campaign v4g, generation speed of the engine on main (not approved, nothing frozen) [skip ci] |
| `192e9a3ee7` | `96270e4341` | 2026-12-30 | Campaign v4g: draft specs, and v4p's scripts for it (check of the fusions, days in two parts) [skip ci] |
| `68de46a375` | `32085d6b07` | 2026-12-30 | Campaign v4g: evaluation with tests, written before any run [skip ci] |
| `2a4096bef2` | `278e97f359` | 2026-12-30 | Campaign v4g: rules in METHOD §13 and the plan corrected; specs stay drafts until the user confirms the five attempts [skip ci] |
| `4052edc8b2` | `d112b9604f` | 2026-12-30 | Campaign v4g: the five specs are FROZEN; the user confirmed the start and the five attempts [skip ci] |
| `3fa581557e` | `d054f110d7` | 2026-12-30 | Campaign v4g: the output check ignored its two parts when the chain called it (STAGES clash), so it compared nothing and stopped; fixed, with a test [skip ci] |
| `e3a55749c5` | `0ee771db53` | 2026-12-31 | Report for campaign v4g, written before any speed was read: README table for the engine on main, a results section, and a check against numbers of the engine before [skip ci] |
| `981fad3021` | `5ca861ae35` | 2026-12-31 | Campaign v4g: day 2 may follow day 1 directly, decided by the user during day 1, before any speed was read; the report says what that costs [skip ci] |
| `aad16ab691` | `7fcdf17042` | 2026-12-31 | Campaign v4g, raw data: pilot and both days, 480 of 480 runs valid, committed before any speed was read [skip ci] |
| `b76f373bd3` | `3163096d30` | 2026-12-31 | Campaign v4g is valid: the README's table shows the engine on main; its text and claims follow, RESULTS.md gets the new section [skip ci] |
| `9f0b8b053c` | `6f9c4ee023` | 2026-12-29 | Exploratory test of the newest llama.cpp: plan, predictions, spec, script and evaluation, before any run [skip ci] |
| `cc642c266b` | `cf0b2709cf` | 2026-12-30 | Newest llama.cpp (7bbd213072): 18 of 18 runs valid, all four predictions hold; four threads are still slower than three [skip ci] |
| `e48d86dda7` | `216d54bffa` | 2026-12-31 | Merge main (newest llama.cpp result) into campaign-v4g [skip ci] |
| `3a58d7495e` | `2b49c4d776` | 2026-12-31 | The tests follow the README's new table: every check now covers the README (engine on main) and the article (engine before) [skip ci] |

## All 223 commits

| Original id | Id in this repository | Date | Commit |
|---|---|---|---|
| `25a1d672f1` | `51d9ff0ed6` | 2026-12-19 | W1 (M0): plan, workspace, CI, harness, model manifest, Pi scripts |
| `d0dc264ffa` | `9c2a6385c8` | 2026-12-19 | M1 (W2): ceilings tools, measurement wrapper, Pi-side campaign runner, baseline table |
| `a4f1b01e98` | `808b0b7ca5` | 2026-12-20 | M2: GGUF v3 parser, dequant, BPE tokenizer, fuzz targets |
| `9912698559` | `0b971efd29` | 2026-12-20 | M3: f32 reference forward + HF fp32 golden harness |
| `4d2e09c6ab` | `24aa9c229b` | 2026-12-20 | M1: baseline-v1 spec with the temperature gate at 75 C |
| `8a3a684d82` | `54caa765f4` | 2026-12-20 | baseline_table: say drift was not checked when a session has no end ceilings |
| `0995f54b5a` | `3baf576680` | 2026-12-20 | M4: samplers, quantised numerics, f16 KV cache, run/bench/eval CLI |
| `0da50120c1` | `46a98d6f74` | 2026-12-20 | METHOD v2: accuracy gates against llama.cpp, frozen before the data |
| `07764aac96` | `4770e6822f` | 2026-12-20 | M4 data: KLD campaign vs llama.cpp b13385, gates pass on all four pairs |
| `b37d785b53` | `787bce033c` | 2026-12-20 | PLAN: M4 accuracy-gate change approved; METHOD: note G1's single-token sensitivity at N = 9 |
| `305a45027c` | `3736d25819` | 2026-12-20 | M5: NEON Q8_0 GEMV on repacked weights, pinned thread pool |
| `a94c9b3378` | `c4c902bd55` | 2026-12-20 | M5 Pi run: N=5, chain and queue scripts for a booked slot |
| `473c10c1fa` | `314565d5ae` | 2026-12-20 | m5-queue: let ssh return after starting the chain |
| `eb3d03f138` | `3ecd35e7d4` | 2026-12-21 | M5: decode table and interim done test from raw records |
| `8723f4190f` | `1d43bdbfb1` | 2026-12-21 | M5: raw decode campaign, kernel log and results table |
| `83a81b4032` | `3b521b5764` | 2026-12-21 | pinfer-lab: run the end ceilings when a session stops on block_cap or max_runs |
| `309d491818` | `9879c598eb` | 2026-12-21 | M1 data: llama.cpp baseline-v1 (320/320 valid) on K-lab; kernel recorded in PLAN |
| `451da04ff2` | `81518eb300` | 2026-12-21 | METHOD/PLAN: record the two accepted M1 decisions for baseline-v1 |
| `65d02c863c` | `da8e09fdb7` | 2026-12-21 | fuzz: make seed.sh executable (fuzz-weekly failed with Permission denied) |
| `73dfe57ae1` | `57da28f213` | 2026-12-21 | baseline_table: read the 0.6B Q4_0 tg anchor from METHOD.md §5 |
| `8853cb4335` | `eed100c45a` | 2026-12-21 | campaign-launch: detach the remote runner so ssh returns at once |
| `bcd863ffa6` | `966fe641a1` | 2026-12-21 | kernels: NEON Q4_0 4-row packed GEMV (xor-0x88 signed nibbles), bit-exact with the scalar dot |
| `9702d7d1d3` | `4e9d5a6159` | 2026-12-21 | model: repack Q4_0 (and the embedding head), fused qkv / gate-up weight layouts, Fusions flags |
| `3a8a31369e` | `f27ea218c3` | 2026-12-21 | model: decode fast path with the five fusions, streaming top-k head, prof feature |
| `83b8d8b041` | `f44d72804a` | 2026-12-21 | clippy: as_chunks in the decode path and synthetic matrix |
| `019c19d98c` | `59209b6096` | 2026-12-21 | cli: --fuse, --no-fast, bench --greedy and --prof |
| `b417c88c24` | `a87b0129b2` | 2026-12-21 | m6: campaign specs, Pi scripts, table and roofline analysis |
| `4be5748606` | `2ee6f6654b` | 2026-12-21 | NUMA diagnosis hooks: --mpol (set_mempolicy) and --skew-pages; m6-numa.sh compares on M5's code path |
| `e7cc58274a` | `de27b14991` | 2026-12-21 | pi/m6-deploy.sh: STAGE_ONLY and PUSH_ONLY modes |
| `702abf86f5` | `cf04c437a5` | 2026-12-21 | eval kld --stepwise/--fuse/--no-fast; harness/m6_verify.sh and kld_cmp.py (decode-path log-probs vs M5's saved file) |
| `534d386c63` | `b3cc69d7fc` | 2026-12-21 | pi/m6-chain.sh, m6-queue.sh: lock-gated start (15 min polls, latest start), budget from the real start |
| `d2696d21c6` | `a6a3b363a2` | 2026-12-21 | m6_table q8: the no-regression verdict compares each build with M5's same build at the same T (was a fixed 6.96 floor); tests |
| `eba87699e9` | `91c15a1b0c` | 2026-12-21 | harness: m6_window_a.py reads the Window A log (GEMV, prefetch sweep, smoke, profile, ABBA fusion pre-screen, thermal gate); tests |
| `2ab6811afd` | `379828ed0c` | 2026-12-21 | M6 Window A data (GEMV, prefetch sweep, smoke, profile, fusion pre-screen); m6-fusion runs at T=2 |
| `dc9150a488` | `619443f487` | 2026-12-21 | pi/m6-chain.sh: log each stage's real rc, stop on an immediate stage failure, pre-flight check for the fan device and a stale benchmode state |
| `67a4f7d61a` | `f4b8b114de` | 2026-12-22 | M6 Window B data and results: decode vs llama.cpp (1.7B 0.901x, 0.6B 0.905x), fusion A/B, Q8_0 like-for-like, roofline, NUMA probes; METHOD section 7 |
| `5e15bbbc5a` | `a3f3bcec7e` | 2026-12-22 | CLI: --fuse defaults to all (bench, run, eval kld); METHOD section 7 notes the change |
| `169a1e1ea3` | `a1fd3a8c76` | 2026-12-22 | kernels: prefill GEMM (gemm.rs): 4-token activation panels, SDOT by-element tile GMxPN (gm 1..3, pn 1..2) with the GEMV's per-block float order, Q4 unpack per tile, L2/K blocking, 2-D part split; tests: bit-identical to the GEMV on ragged shapes, tile == scalar for every GMxPN |
| `8fe60b7787` | `41fc36b8d6` | 2026-12-22 | Prefill on the GEMM: model prefill.rs (GemmCfg, panels shared by qkv and gate/up, 2-D thread grid over groups x panels), per-phase threads (--threads-decode; pool wakes only the active workers, pinned from the last CPU down), CLI --gemm-blocking/--gemm-grid/--gemm-min-tokens; tests: prefill GEMM == GEMV bit for bit over blockings, grids and thread counts |
| `240272b9af` | `4bf1961321` | 2026-12-22 | Prefill attention in tiles of 16 query rows x one KV head (keys and values read once per tile, round-robin items over threads): the same bits as attend per query row; test tiled == attend for f32/f16, keys before the call, 1-4 threads |
| `e41c2cb038` | `c0c5fff8de` | 2026-12-22 | Layout vs backing hooks (M6 open finding): --repack-backing anon\|file:DIR moves the repacked weights into a read-only file mapping (same bytes, name removed once mapped; bench JSON records repack_backing); gemv --layout packed\|stored --mem anon\|file:DIR; tests: file-backed weights give the same bits, the four GEMV layout x backing combinations agree |
| `db7297662c` | `f2224fa261` | 2026-12-22 | prof: time the prefill forward pass op by op (one report token per call; new op quantize_panels; GEMM products with weight bytes and 2*rows*cols*t ops, attention with its score/value ops); test with the prof feature |
| `8694c1bce6` | `be788116d1` | 2026-12-22 | pinfer gemm: GOP/s and % of the SDOT peak (153.5 GOP/s per core) of the prefill GEMM on a synthetic repacked matrix, sweeping --blocking (repeatable), --grid and thread counts, with the panel quantisation timed apart; the GEMM driver is now shared free functions (fill_panels_on, gemm_on); test: synthetic GEMM == synthetic GEMV bit for bit |
| `178794b108` | `fe5177089b` | 2026-12-22 | kernels: proptest (fixed seed) of the dispatched GEMM against the scalar GEMV-order reference on random ragged shapes, contents and blockings |
| `4b259353fb` | `12470fc76a` | 2026-12-22 | M7 Pi scripts and campaign specs: pi/m7-window1.sh (A76 unit tests, pinfer gemm tile/blocking sweep on the 1.7B prefill shapes, GEMV layout x backing 2x2, decode backing A/B, pp512 smoke with tiles and grids, prefill profile, llama.cpp 1.7B Q8_0 pp512 T=3/4 probe), m7-deploy/chain/queue; campaigns m7-prefill (done test, 1.7B Q8_0+Q4_0 pp512 vs both llama.cpp builds, T=1..4, N=5), m7-prefill-06b (N=3), m7-decode (tg128 no-regression vs M6, N=5) |
| `dd42b20202` | `1dae71285d` | 2026-12-22 | METHOD section 8: M7 rules (prefill GEMM and its flags, tiled attention, per-phase threads, pin order, done test at T=4 and best T, GEMM peak, tile choice from window 1, decode no-regression vs M6, accuracy, layout vs backing, profiler) |
| `39e11ba429` | `0d2245fb45` | 2026-12-22 | harness: m7_window1.py reads the window-1 log (GEMM sweep GOP/s and % of SDOT peak, blocking with the least 1.7B layer GEMM time over valid cells, thread scaling and grids, GEMV layout x backing, decode backing A/B, pp512 smoke, prefill profile, llama.cpp probe and peak RSS); tests |
| `e7f34879d1` | `e99ed9f880` | 2026-12-22 | harness: m7_table.py, the prefill done test (pinfer over the faster llama.cpp build at T=4, target 0.6, plus each engine's best T) and the decode no-regression check against the same M6 engine at the same T; tests |
| `2e76f4f112` | `77d33a40aa` | 2026-12-22 | harness/m7_verify.sh: the prefill GEMM and tiled attention (batch at the default, 1 and 4 threads) and the decode path must give M4's saved log-probability records byte for byte |
| `134362d592` | `ec9b5eeba4` | 2026-12-22 | M7 window 1 data and the default GEMM blocking 1,2,64,64 (least 1.7B layer GEMM time at T=1 and 4 for Q8_0 and Q4_0, fastest pp512 at T=4); METHOD section 8 records the choice |
| `3c2ffd341a` | `bcea634e81` | 2026-12-22 | pi/m7-chain.sh: m7-prefill estimated at 110 min from window 1's pp512 timings (llama-bench's full warmup prompt, cool-downs); m7-queue.sh budget 180 min |
| `6b1f1af224` | `7a5e50ce6f` | 2026-12-22 | Window-1 report moved to data/derived/m7-window1/ (M6's layout); references updated |
| `75717b8c06` | `02062d85db` | 2026-12-22 | METHOD section 8: the Q8_0 pp512 smoke gain of the chosen blocking is about 1.3 % between steady repetitions, not 4 % |
| `2cff9471c6` | `abc9b7c831` | 2026-12-22 | M7 window 2 data and results: 1.7B pp512 at T=4 Q8_0 1.669x and Q4_0 0.714x llama.cpp (best T each: 1.175x, 0.714x), decode parity with M6, 0.6B table, GEMM efficiency, roofline |
| `d8658fe29f` | `9ee9e6b596` | 2026-12-22 | PLAN 4.6, METHOD 6.4 (v3): perplexity gate is equivalence within +-0.5 % (user, 2026-12-22), fixed before any full-file result |
| `8b213346ba` | `e0daf2301e` | 2026-12-22 | pinfer eval ppl: llama-perplexity chunking and scoring, per-chunk sums at full precision, resumable |
| `d381e7821c` | `c4db97eedb` | 2026-12-22 | M8 harness: per-chunk match, quality table with paired bootstrap, Pi block/chain/deploy scripts; M4 gates.md PPL F16 column taken from the direct run |
| `f13848522c` | `3804d39079` | 2026-12-22 | m8_quality.py match: compare the chunks both files have |
| `1f36f14bef` | `90ba3f5795` | 2026-12-22 | M8 laptop match data: F16 per-chunk NLL within 0.00013 nats of llama-perplexity, all 584 chunks' tokens equal; METHOD 6.4 |
| `bc875ae424` | `c65e46ee88` | 2026-12-22 | m8_quality.py: count samples with the soft temperature limit active; note that hot runs give no speed figures |
| `2e542b9486` | `cc97e1178c` | 2026-12-22 | m8-pace.sh: pause the quality run's engine at 78 C and continue it at 68 C (timing only, no sudo) |
| `15e011b4db` | `3d1cf10406` | 2026-12-22 | M8 block: temperature pacer and stop rule on the Pi, llama.cpp's PPL before pinfer's if it fits, laptop test; paused time in the quality table |
| `e69ffafc50` | `671c6d0bcf` | 2026-12-22 | m8-block.sh: a step is done only after a recorded clean exit (a killed llama-perplexity log already has 'Same top p' in its header); hash check on every start |
| `0b442e11e2` | `c977a2d407` | 2026-12-23 | Quality table: count and list the completed chunks of every run; m8-finish.sh finishes a cut-off block in added window time |
| `b60b033475` | `7d704394cf` | 2026-12-23 | Drafts: M8 results (numbers to come) and an outline for write-up #1 |
| `612e11689b` | `7f3d1d5155` | 2026-12-23 | M8 table: check build, settings and text of every run; never leave an old verdict |
| `db005a57d6` | `908e131bec` | 2026-12-23 | M9 phase 1: results-v1 spec, pilots, d2048 draft; tg@depth tests and --stop-by in pinfer-lab; m9 deploy, queue, chain and extras; report.py, claims.toml, claims.py and the claims CI job; METHOD section 9 |
| `f5fb51cb94` | `f91d88f7ca` | 2026-12-23 | M9 split into blocks A-D, each its own campaign with its own ceilings; review fixes: sessions and extras end by the stop time, a signal or a throttle bit ends the chain, engine hashes per session, torn-line repair, stricter claims check; runner test with a stand-in engine |
| `82f424a3d6` | `88caf37351` | 2026-12-23 | M9 chain: plan to end 4 min before the kill time; killed extras end the chain; no second pilot; freed fd in sleeps; a block out of time leaves the extras their turn. Report: a cut-off ceiling pass counts as missing |
| `ad3482d7e6` | `da041476c9` | 2026-12-23 | M9 chain test: the 4-minute margin, the kill at the stop time, a second chain, and leftover sleeps of a killed chain |
| `5afbc6418e` | `ae1943e1bb` | 2026-12-23 | M9 chain: the pilot's records are checked at queue time, so no block gets past a hot, unfinished or missing pilot; chain test 26 scenarios |
| `83df3a0754` | `ca0800f90f` | 2026-12-23 | M8 results: D3 passes, PPL ratio 0.99994 (Q8_0) and 1.00074 (Q4_0) with both 95 % CIs inside 0.995-1.005, KLD gates G1-G3 pass at N = 40 |
| `228580b2ed` | `ab5e4e46ab` | 2026-12-23 | M8 results: the largest single-chunk differences, and what Q4_0's 'CI contains 1' depends on |
| `6e42d476a3` | `49cbf1ecf8` | 2026-12-23 | M9 extras: cached bytes read with mincore from Python, as the Pi has no fincore |
| `5678a4e272` | `74b54888cb` | 2026-12-23 | M8 results: laptop check of the outlier chunks (pinfer agrees across machines, llama.cpp moves by up to 0.16 nats) |
| `392b9736cb` | `50898cb125` | 2026-12-23 | M8 results: correct the spread quoted for chunk 579 |
| `fafb76593c` | `bd7728b371` | 2026-12-23 | M9 results, blocks A and B (pp512, tg128; N=10, 480 of 480 runs valid): report, roofline, load time, profile; README claims from the new data |
| `cdefc90186` | `ee409323af` | 2026-12-23 | README: 1.7B Q8_0 decode given as 1.03x, under the three percent that counts as a gain |
| `4092478de8` | `3fa012aad3` | 2026-12-23 | README: 1.7B Q8_0 prefill leads only at four threads, peak memory ratio, exact scope of the claims job; RSS column labelled MiB; METHOD note on the decode ceiling share |
| `4125c316f8` | `cf85e0cb15` | 2026-12-23 | M9 chain (untested): stages for blocks C and D behind their own clean pilot, governor check in the pre-flight; the queue refuses draft specs |
| `36c99444c2` | `81234f807e` | 2026-12-23 | Prefill gap analysis from M9's per-op profile; write-up outline updated with M8 and M9 figures |
| `de69472b90` | `7d1a33b5f7` | 2026-12-23 | Prefill: norms, RoPE, cache writes, residuals and SiLU run on all threads |
| `77bd1bffd2` | `ae9762018a` | 2026-12-23 | Prefill attention: widen each cached row once per tile, four queries per pass |
| `a9ff5928ce` | `528ba53a12` | 2026-12-24 | Roofline page: a share of SDOT and a bound for the matrix products only; attention and the small steps are f32/f16 work on cached data |
| `7332f46626` | `97425115b4` | 2026-12-24 | M9 depth-2048 pilot: pinfer at T=4 breaks the 75 C gate (highest 78.2 C), so blocks C and D are postponed |
| `069c7613f5` | `a62ba30e33` | 2026-12-24 | pi/prefill-ab.sh: exploratory A/B of the prefill changes against M9's binary |
| `449fae6cbd` | `70d1fa17eb` | 2026-12-24 | Prefill A/B on the Pi: 1.20-1.39x at pp512, output identical; decode attention runs on one thread |
| `e6d05acc87` | `c2881ee25c` | 2026-12-24 | Generation: split attention over the KV heads instead of one chunk (same bits) |
| `cfa9612397` | `638a337319` | 2026-12-24 | M9 v2 drafts: blocks A-D again on the faster build, depth 2048 at T=1-3, two three-round pilots; chain and queue use the v2 names and ~/pi-infer/m9v2 |
| `e70f1f6197` | `148753a55c` | 2026-12-24 | pi/prefill-ab.sh: stages for the generation fix |
| `0e436d07ef` | `d7a7da35d5` | 2026-12-24 | Test the split generation attention in the 1.7B shape; compare outputs on 1-4 threads |
| `0814476b66` | `30efe8cbb2` | 2026-12-24 | Generation at depth 2048 is 2.0-3.2x faster with split attention; output identical on 1-4 threads |
| `12a8aa3c37` | `bca9b63bb5` | 2026-12-24 | Merge prefill-threads at 0814476: threaded prefill steps and decode attention, the build for M9 v2 |
| `0b24075d0b` | `25a6e1ac10` | 2026-12-24 | M9 v2: freeze pilot-v2, blocks A and B and pilot-v2-d2048 on the engine of e6d05ac; C and D wait for their pilot |
| `1ffff72d9b` | `d795661307` | 2026-12-24 | KV cache laid out per head: a head's keys and values are consecutive (same bits) |
| `8b81ce1636` | `b94dbaa8a0` | 2026-12-24 | pi/prefill-ab.sh: compare any two binaries; prefill stage for the cache layout |
| `c43e347bd0` | `60116c3367` | 2026-12-24 | Report: planned threads per test with a stated reason, campaign version, and a comparison with an older build |
| `75172c39db` | `717fe4ac57` | 2026-12-24 | Report: show an older build's speeds beside the new ones without a ratio, as METHOD.md §10 requires |
| `25a237afc9` | `71ac6b4fcf` | 2026-12-24 | Write-up #1: first draft with marked gaps for the M9 numbers; METHOD §10: llama.cpp's T=4 was faster at depth 2048 for Q8_0 too |
| `06b4f5721c` | `d2300e6e76` | 2026-12-24 | Merge branch 'main' into m9-campaign |
| `e4e38e7b2e` | `3ab1dd8053` | 2026-12-24 | Write-up figures generated from the raw data and checked like the tables; one colour per engine |
| `723593388a` | `9be044cb45` | 2026-12-24 | pi/m9-pull.sh copies and checks the v2 data; harness/m9_results.py judges it and prints every gap of the write-up |
| `4183f6882a` | `1eb18a4a1f` | 2026-12-24 | harness/repro.sh repeats one published ratio from a clean clone; report.py writes the cells it can repeat |
| `6964576d1e` | `3bb6bbaaeb` | 2026-12-24 | Plan for faster 4-bit prompts: the kernel is near its own limit; an exact float conversion raises it |
| `d35ff38fda` | `36979c2b1a` | 2026-12-24 | repro.sh: llama.cpp no longer labels itself with this clone's commit |
| `bb27d995bb` | `7597af8bfe` | 2026-12-25 | GEMM: integer sums become floats by an add instead of scvtf (same bits); peakops --kernel cost times the loop's other instructions |
| `cade43bfc6` | `da8e039bf0` | 2026-12-25 | GEMM: full tiles keep their sums in the output instead of copying them (same bits) |
| `4996bdfa52` | `4978293f3c` | 2026-12-25 | Pi scripts of the Q4_0 kernel A/B |
| `260e97ffef` | `734f7776f2` | 2026-12-25 | Q4 kernel A/B: analysis with the decision rule; peakops takes lists with 'cost' |
| `418d3a5d8b` | `fafa1f3940` | 2026-12-25 | Q4 plan: what was built, and the cost of a tile call from M7's sweep |
| `198eabda64` | `ec5c7fedc8` | 2026-12-25 | Q4 plan: strip-length figures at one NC |
| `2c9a6325fc` | `2bbcb0f19c` | 2026-12-25 | M9 v2 data: blocks A and B (480 of 480 runs valid), both pilots clean, profile and load logs; freeze blocks C and D |
| `21af8d3843` | `3768cd869e` | 2026-12-25 | Report results v2 (blocks A and B, 480 of 480 runs valid): tables, charts, README claims and the draft's numbers; v1 shown as 'before', never as a ratio |
| `9501c3d588` | `2e6055483c` | 2026-12-25 | Merge branch 'm9-campaign' into q4-kernel |
| `2eb8900cfd` | `bd2169684d` | 2026-12-25 | Q4 plan: gap and projections from campaign v2's profile |
| `473361ea07` | `7a67eb8e22` | 2026-12-25 | Cache layout on the Pi: 1.19-1.58x generation at depth 2048, same output |
| `e45a451c83` | `88978b33a6` | 2026-12-25 | Q4 kernel on the Pi, first series: output identical, kernel faster, pp512 lost 21 of 54 runs to heat; a second series from 55 C decides |
| `f83585b519` | `7f99907325` | 2026-12-25 | repro.sh on the Pi from a clean clone: 0.910 against the published 0.908 (1.7B Q4_0 tg128, 10 + 10 runs valid) |
| `2284d13ba3` | `9164866f43` | 2026-12-25 | Prefill GEMM: blocking 1,2,128,128 by default (candidate; kept only if its dumps are identical on the Pi); A/B script compares dumps per binary and starts runs at 55 C |
| `88a7cf06ab` | `8737697488` | 2026-12-25 | Kernel A/B, second series (54 of 54 runs count): new 1.030x, larger blocks 1.054x on 1.7B Q4_0 pp512; verdicts need a binary's own dumps |
| `3f28651aa2` | `1e61ad67b7` | 2026-12-25 | Q4 kernel and blocking 1,2,128,128 kept: pp512 1.7B Q4_0 1.054x [1.043, 1.065] against campaign v2's build, dumps byte-identical (exploratory A/B, no published number changes) |
| `891e21e410` | `205b774b41` | 2026-12-25 | Merge q4-kernel (3f28651) into kv-layout: one engine for the next campaign |
| `01a26f5798` | `919d43fe40` | 2026-12-25 | Campaign v3 prepared (drafts): specs, METHOD §11, and an output check of the installed binary that must pass before any campaign starts |
| `37ba34bfe2` | `c35746ae9b` | 2026-12-25 | METHOD §11: the measured heat margin at depth 2048 |
| `1008e9aa25` | `4927c87b00` | 2026-12-25 | Merge engine-v3 (891e21e): per-head cache layout and the faster prefill kernel, for campaign v3 |
| `a2f0660077` | `f06fe8263f` | 2026-12-25 | Freeze campaign v3's pilots and blocks A and B on engine-v3 (891e21e); C and D stay drafts until the depth-2048 pilot is clean |
| `990d13fa48` | `38d515b540` | 2026-12-25 | Output check with the campaign's own setting: --fuse all, token by token and at a 2,048-token prompt, new build against campaign v2's |
| `9c99e3fc65` | `ac50efce9d` | 2026-12-25 | docs/prefill-ab.md: eight last-digit corrections and narrower claims after an independent recount (engine unchanged) |
| `9ff583aae5` | `863e09dedc` | 2026-12-25 | Test: cache capacity, reuse, copies and a full cache never change a bit (8 KV heads, chunked prompt, fused decode) |
| `685df1ced7` | `a7c6ff616f` | 2026-12-25 | Report ready for campaign v3: claims.py --update, the write-up's numbers checked, KV cache in the depth-2048 ceiling |
| `fbe2f5ce51` | `6d0845fea3` | 2026-12-25 | Fix: --threads-decode now applies to every product of a generated token |
| `f1ff938bf8` | `02cf21722f` | 2026-12-25 | Write-up: corrections from an independent fact check (heat while reading the prompt, what the fusion gains are measured against, --threads-decode's gap, limits of the accuracy tests) |
| `e7a6202486` | `2efa6c6e38` | 2026-12-25 | Claims: a sentence with old wording, old logs or a mixed-build ratio can't pass a new campaign |
| `14899f6322` | `219c2abc4e` | 2026-12-25 | Pi scripts: a hot pilot stops blocks A and B only; the installed binary is checked again at the start |
| `a7db9ddff4` | `1fa0b6d39e` | 2026-12-25 | Write-up: which products ignore --threads-decode, and that the fix is not in the measured build |
| `6a5b27c862` | `78c3fd369c` | 2026-12-25 | gemm: largest block sum is 524288; tests for it, for tiny activations, for continued parts, and for the sign of zero |
| `fd55b4353a` | `3b1d45732e` | 2026-12-25 | Fused multiply-add in the matrix and attention kernels (changes output bits; trial) |
| `981acd6456` | `f0c046b762` | 2026-12-25 | Vector exp for softmax and SiLU (changes output bits; trial) |
| `1eccf93cb9` | `7b748ba0e1` | 2026-12-25 | Pi A/B: three-way stage for fused multiply-add and the vector exp |
| `6dabb3676b` | `3146a7f9ed` | 2026-12-25 | Pi A/B: wait for a booked slot, with a latest start and a hard stop |
| `39405b1320` | `dd0875fd94` | 2026-12-25 | METHOD §11: the output check with the campaign's fusions on, 20 of 20 identical, before any v3 run; its logs |
| `41d5ecb321` | `abd9bb25b0` | 2026-12-25 | Pi A/B: turn benchmode off also when the time limit stops the run; a test that stops it at many moments |
| `c5e10ff321` | `aca00bfdcb` | 2026-12-25 | vexp: test the NEON exp directly, the cut-offs as numbers, and the maximum at every place |
| `bd6f79ae5d` | `426822a150` | 2026-12-25 | fast-math: M4's accuracy gates pass on all four models; 1.7B on 40 chunks; write-up |
| `ea6f201bc8` | `2f5fc4dd4e` | 2026-12-26 | fast-math: full-text perplexity check, set up before any result |
| `98b08d3836` | `76251bd994` | 2026-12-26 | METHOD §11: if pilot-v3-d2048 fails on heat, blocks C and D run with T = 1-2 only (decided before that pilot started) |
| `7a3eb869e1` | `c94ead74db` | 2026-12-26 | Chain: after a pilot-v3-d2048 that failed on heat alone, C and D may run with T = 1-2 only; a throttle or clock reason stops both |
| `9498e5c4b5` | `2a534a1381` | 2026-12-26 | M9 v3 data: blocks A and B complete (240/240 valid each), both pilots clean, profile and load logs; blocks C and D frozen |
| `777474e77c` | `87bfc429bd` | 2026-12-26 | Results: campaign v3 (blocks A and B, 480 valid runs) replaces v2 in README, RESULTS, ROOFLINE, figures and the write-up; claims tests no longer depend on one campaign's numbers |
| `1dfd2a0aad` | `0fb519c360` | 2026-12-26 | M9 data: block D (0.6B after 2048 tokens, 1 to 3 threads), 180 of 180 runs valid |
| `9c334401c7` | `6c234590d8` | 2026-12-26 | Write-up: block D is done; what section 9 must say about llama.cpp's flash attention |
| `d7a7d47747` | `6d34a8de99` | 2026-12-26 | fast-math: full-text perplexity, 1.7B Q4_0 passes (1.00097 [0.99994, 1.00202] against llama.cpp); Q8_0 not finished |
| `1cbcf76a87` | `a3d15b5d9a` | 2026-12-26 | Extra test E: llama.cpp with flash attention off after a 2048-token prompt; rules, frozen spec and chain stage, written before any run of C or E |
| `90cea14b23` | `90bed06692` | 2026-12-26 | Extra test E's analysis and the report's facts for the long prompt, written before any run of C or E; draft of write-up section 9 with block D's numbers; memory sentence limited to 'without a long prompt' |
| `b3e0e4332f` | `dbc483bfa5` | 2026-12-27 | fast-math: rule for the Pi speed test and the script that applies it, before any result |
| `0ec73e3917` | `de700a3d29` | 2026-12-27 | Say which model and build the first long-prompt trial used, that it had one llama.cpp run per setting, and that the extra time per token compares two blocks |
| `6d2b8c1c31` | `beb1ab9003` | 2026-12-27 | fast-math: Pi speed test, 108 runs; one cell one pair short, so three more rounds of it are defined before they run |
| `3073d0e558` | `9a4709de3e` | 2026-12-27 | fast-math: result of rounds 1 to 6 on the Pi |
| `9af6eb9ebc` | `bebf9a9c26` | 2026-12-27 | fast-math: verdict on the Pi: fused multiply-add passes the 2 % rule, vector exp fails it; accuracy so far is for both together |
| `60720d7deb` | `d797d780a8` | 2026-12-27 | fast-math: accuracy check of fused multiply-add alone, rule before any run; the gate script resumes after a stop |
| `953c32fbe0` | `46f591a71d` | 2026-12-27 | fast-math: fused multiply-add alone fails gate G1 on 1.7B Q8_0 (1.178) through one token; the gate script now reads the verdict |
| `cb867125aa` | `27d41c8eb1` | 2026-12-27 | Block C data: 1.7B after a 2048-token prompt, 180 of 180 runs valid; extra test E was skipped for lack of time |
| `525a525364` | `38ebf073ea` | 2026-12-27 | Results after a long prompt: pinfer 1.53x and 1.84x (1.7B), 2.20x and 2.64x (0.6B); campaign v3 complete |
| `6d9a5fc170` | `1fbdfc21a7` | 2026-12-27 | Write-up: M8's four points on sections 5 and 9 |
| `c6c68e1d13` | `929e5b1e5a` | 2026-12-27 | fast-math: the user runs the full text despite the failed gate; written before the new engine has scored a chunk of it |
| `eea25ac7a9` | `ba5db22fad` | 2026-12-27 | A sampler for llama.cpp's generation: which functions take the extra time after a long prompt |
| `c92e0e53dc` | `c7b10d10af` | 2026-12-27 | Revert "vexp: test the NEON exp directly, the cut-offs as numbers, and the maximum at every place" |
| `871370f0f9` | `b7fe8ab7a8` | 2026-12-27 | Revert "Vector exp for softmax and SiLU (changes output bits; trial)" |
| `3ac577f200` | `23af065122` | 2026-12-27 | fast-math: thread count of the full text may change between chunks, checked digit for digit; the branch without the vector exp |
| `af76d80ece` | `07c915753b` | 2026-12-27 | Merge branch 'fast-math' into fast-math-fused |
| `f3f1158b0b` | `d6fd9adabb` | 2026-12-27 | M9 extra test E, raw data: llama.cpp with flash attention off after 2048 tokens, 60 of 60 runs valid |
| `b3eb754007` | `de2f5ac3ea` | 2026-12-27 | Extra test E: after a long prompt llama.cpp is 1.48 to 2.14 times as fast with flash attention off; the README and the write-up now give pinfer's ratio against that (1.03 to 1.26) |
| `ae6ebaae0b` | `2810294958` | 2026-12-27 | llama.cpp profile: also after the long prompt with flash attention off, if the time allows |
| `63759c7263` | `18957a9d4a` | 2026-12-27 | Extra tests F and G, before any run: llama.cpp with flash attention off for tg128 and pp512 (specs, METHOD.md §11, analysis, chain stages) |
| `48e18346b8` | `9ac9e6f7c8` | 2026-12-27 | llama_profile.py: the profile's samples as ms per token and thread, by function |
| `23de183940` | `d6bb22d852` | 2026-12-27 | Profile of llama.cpp after a long prompt: 86 to 89 % of the added time is attention (write-up section 9, METHOD 11, 5 claims) |
| `00d3d250d7` | `ca0eec44b4` | 2026-12-28 | Docs: four statements that later work made wrong (blocking default, decode attention, Q4 plan in v3's build, what of llama.cpp was profiled) |
| `42aa07e5f8` | `681841a6ea` | 2026-12-28 | Write-up: say that AI sessions wrote the code (the user's yes, 2026-12-28), and nothing else in it implies otherwise |
| `41fe870207` | `0e1f8f80a7` | 2026-12-28 | README: drop 'hand-written' (the user's decision, 2026-12-28) |
| `21da4d6859` | `395c6b4feb` | 2026-12-28 | Raw data of tests F and G: flash attention off for short prompts, 240 of 240 runs valid |
| `b36bd2e5e3` | `209ac8d272` | 2026-12-28 | Tests F and G: without a long prompt, flash attention off makes llama.cpp slower in all eight cells, so its default stays the yardstick (README, RESULTS, write-up section 9, METHOD 11, 8 claims) |
| `331315aca2` | `6e59fc9052` | 2026-12-28 | Disclose the repeat in tests F and G: Qwen3-1.7B Q8_0 generation is level with llama.cpp's default (1.003), not 1.03x ahead |
| `48c6cd26ec` | `df671b8932` | 2026-12-28 | METHOD: where the shift between campaign v3 and tests F and G sits (two threads and more; memory ceilings moved the same way) |
| `b30286c370` | `be008ff217` | 2026-12-28 | METHOD: the Wi-Fi driver's console lines cost about 2 % of one core during F and G (measured in another project) |
| `f416418730` | `e343d04401` | 2026-12-28 | Fused multiply-add alone, full text on both 1.7B files: within 0.5 % of llama.cpp's perplexity (Q8_0 0.99994, Q4_0 1.00046); the check stays not passed because gate G1 failed |
| `0bd2389c4e` | `01a14326e9` | 2026-12-28 | Merge fast-math into fast-math-fused: full-text result (docs and data only) |
| `04441ac762` | `637f85bc07` | 2026-12-28 | fast-math: the user keeps fused multiply-add for the engine version after M9's; not merged |
| `ee20374bee` | `cb1a5725a1` | 2026-12-28 | Merge fast-math into fast-math-fused: decision to keep fused multiply-add (docs only) |
| `f67233ce19` | `bac6dd1ddb` | 2026-12-28 | README and RESULTS name the measured engine commit (891e21e), checked against every campaign's frozen spec |
| `c5e903d05e` | `011c6119c9` | 2026-12-28 | ROOFLINE: the engine commit, as in RESULTS |
| `5abd1f6743` | `41703b8925` | 2026-12-28 | Draft of campaign v4p: prompt speed with fused multiply-add on two days, evaluation and tests written before any run |
| `a17f27ecfd` | `c2b31e8a2a` | 2026-12-28 | Campaign v4p draft: the evaluation tried on M9's runs from two days; the 0.6B ratios move by up to 5 % between days |
| `f9c758c502` | `fed240621c` | 2026-12-28 | Merge m9-campaign into fast-math-fused: the README that names the measured engine |
| `cc5efbd814` | `99a10a96f7` | 2026-12-28 | README: the speeds belong to 891e21e; the engine since uses fused multiply-add |
| `5b2d6e7998` | `d0afd505d2` | 2026-12-28 | Campaign v4p draft: the output check against the laptop's checksums and the quiet-kernel-log check, with a fake-Pi test |
| `9ad4cfbcd7` | `01c3251ee0` | 2026-12-28 | Merge fast-math-fused (cc5efbd) into the draft: campaign v3's scripts, data and README as they will be on main |
| `5641daff10` | `3e5a90886f` | 2026-12-28 | Campaign v4p draft: deploy, queue and chain scripts with a fake-Pi test, unit tests in the check, and a limit on how long one day may take |
| `2f47adcf3a` | `6f5b9be837` | 2026-12-28 | Merge m8-quality: outlier chunks checked on the laptop, prefill gap analysis |
| `0391436d2d` | `5842a87618` | 2026-12-28 | Merge gemm-test-gaps: more engine tests, and --threads-decode applies to every product of a generated token |
| `190508b095` | `4ff73f2803` | 2026-12-28 | Merge fast-math-fused: the engine uses fused multiply-add (published speeds stay those of 891e21e) [skip ci] |
| `944789e2f9` | `d2877d6c66` | 2026-12-28 | Merge main (190508b) into the campaign draft |
| `025fb91df0` | `acac5cbc8d` | 2026-12-28 | PLAN: the user's decisions of 28 December; campaign draft: the merge is done |
| `0c63320fb3` | `bd9d736e6f` | 2026-12-28 | Campaign v4p: rules in METHOD.md §12, specs frozen; the engine is built from its own checkout of main |
| `ddb5d89919` | `e4e4b89249` | 2026-12-28 | METHOD §12: the rule on repeated runs is in §2 |
| `7a52b1dc8a` | `98baa5f6fd` | 2026-12-28 | v4p: the output check's prompts are in the repository and copied with the engine |
| `7c16423868` | `c6bf510bd6` | 2026-12-28 | v4p: copy the runs and the chain's logs back from the Pi |
| `8a3f7bb299` | `3186f6a132` | 2026-12-28 | v4-check: refs can do one model at a time |
| `90975f013b` | `373b0c28a9` | 2026-12-28 | Two outdated texts: where the prefill defaults come from, and the KV cache layout in PLAN |
| `3383ffd85e` | `d1521caa45` | 2026-12-28 | Merge m9-campaign: two outdated texts corrected (prefill defaults, KV cache layout in PLAN) [skip ci] |
| `b29efe6ff4` | `159b490a82` | 2026-12-28 | Before publishing: mask the board's hardware address in the raw data, take personal notes out of the plan, credit llama.cpp's licence, and guard both with a test |
| `af9143f24d` | `e858eba0b8` | 2026-12-28 | Write-up 1: edited for a first-time reader; test conditions, the same-thread ratios, the changed engine and the right commit for a repeat are stated |
| `7d0c6ce067` | `e8c78f447d` | 2026-12-28 | README: what the terms mean, how to build and run, who wrote the code, accuracy, and a link to the article |
| `608cdcab0c` | `7d6b21faf1` | 2026-12-28 | v4-pull: mask the board's hardware address in the copies |
| `9bb2aa224c` | `d78de095e0` | 2026-12-28 | v4-pull-test: no whole address in the file |
| `299d28821e` | `533d85dad6` | 2026-12-28 | Merge public-ready: hardware address masked, personal notes out of the plan, llama.cpp credited, write-up 1 and README edited for first-time readers [skip ci] |
| `128639d77e` | `b73602adff` | 2026-12-28 | v4-chain: recognise campaign v3's binary by its recorded sha256, not by a commit name it doesn't carry |
| `94b228d5ab` | `52be15a912` | 2026-12-28 | Merge main (299d288: ready for the public, hardware address masked) into campaign-v4-draft |
| `4960b71461` | `87f02ec907` | 2026-12-28 | Campaign v4p's section in the report, written before any of its speeds was read |
| `62ab266349` | `7e50bf0b36` | 2026-12-29 | Campaign v4p: output check, pilot and day 1 (160 of 160 valid); speeds not read yet |
| `38bd7bb4b7` | `9de69bf401` | 2026-12-29 | Campaign v4p's README note: its own paragraph, and one sentence for models without a claim (rehearsed on invented speeds) |
| `0897ee80b0` | `2951ba4f6a` | 2026-12-29 | Campaign v4p: day 2 (160 of 160 valid, 0 kernel lines) |
| `6b601d1a24` | `a4c0c28103` | 2026-12-29 | Campaign v4p: results. Prompts 7 to 12 % faster with fused multiply-add; 1.57x llama.cpp on 1.7B Q8_0, 0.96 to 0.97x in Q4_0 |
| `84277f8a98` | `9ab8c8eedd` | 2026-12-29 | Merge campaign-v4-draft: campaign v4p, the prompt speed of the engine with fused multiply-add (320 of 320 runs valid) [skip ci] |
