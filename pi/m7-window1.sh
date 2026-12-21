#!/usr/bin/env bash
# On the Pi, after pi/m7-deploy.sh (M7 window 1, exploratory; METHOD.md section 8):
# NEON == scalar on the A76, the prefill GEMM tile and blocking sweep
# (`pinfer gemm`), the GEMV layout x backing 2x2 and the decode backing A/B
# (the M6 open finding), a pp512 smoke with tiles and grids, the prefill
# per-op profile, and the llama.cpp 1.7B Q8_0 pp512 T=4 probe. About an hour.
# Stages can be picked:
#
#   STAGES="tests gemm gemv backing pp prof llama" ~/pi-infer/bin/pi-lock run pi-infer "M7 window 1" -- ~/pi-infer/m7/m7-window1.sh
#
# Every timed line is bracketed by temperature and throttle readings; a run at
# 75 C or above, or with a throttle bit newly set, does not count (METHOD.md).
set -euo pipefail
cd "$HOME/pi-infer/m7"
STAGES=${STAGES:-"tests gemm gemv backing pp prof llama"}
MODELS=$HOME/pi-infer/models
P=./pinfer-musl
PROF=./pinfer-musl-prof
LD=$HOME/pi-infer/llama.cpp/build-default/bin/llama-bench
LP=$HOME/pi-infer/llama.cpp/build-pthread/bin/llama-bench
# File backing on ext4 (the root file system), not tmpfs: page-cache pages of a
# real file, like the GGUF mapping of --no-repack.
BACKING=$HOME/pi-infer/backing
temp() { cat /sys/class/thermal/thermal_zone0/temp; }
state() { echo "state temp_mC=$(temp) throttled=$(vcgencmd get_throttled | cut -d= -f2)"; }
cool() {
  for _ in $(seq 120); do
    (($(temp) < 55000)) && return 0
    sleep 5
  done
  echo "warning: still $(temp) mC after 10 minutes; carrying on" >&2
}
want() { [[ " $STAGES " == *" $1 "* ]]; }

sudo -n /usr/local/sbin/pinfer-benchmode on
trap 'sudo -n /usr/local/sbin/pinfer-benchmode off; rm -rf "$BACKING"' EXIT
uname -r
cat COMMIT
state
# The campaign's CPU sets: fill from the top, CPU 0 (IRQs) last.
cpus=([1]=3 [2]=2,3 [3]=1,2,3 [4]=0-3)

if want tests; then
  echo "== unit tests on the A76"
  bad=0
  for t in ./test-*; do
    echo "-- $t"
    "$t" --quiet 2>&1 | tail -3 || bad=1
  done
  echo "-- forced scalar"
  for t in ./test-pinfer-kernels ./test-pinfer-model; do
    PINFER_ISA=scalar "$t" --quiet 2>&1 | tail -3 || bad=1
  done
  ((bad == 0)) || { echo "UNIT TESTS FAILED"; exit 3; }
fi

if want gemm; then
  # Qwen3-1.7B prefill products at 512 tokens (one pp512 ubatch):
  # gate/up 6144x2048, down 2048x6144, q/o 2048x2048, k/v 1024x2048.
  # Every tile at NC=KC=64; for three tiles a grid of NC x KC.
  tiles=()
  for gm in 1 2 3; do for pn in 1 2; do tiles+=(--blocking "$gm,$pn,64,64"); done; done
  sweep=("${tiles[@]}")
  for tile in 2,1 2,2 3,2; do
    for nc in 32 128 256; do for kc in 16 32 128; do sweep+=(--blocking "$tile,$nc,$kc"); done; done
  done
  echo "== GEMM sweep (pinfer gemm, 512 tokens), pinned"
  for ty in q8_0 q4_0; do
    for shape in 6144x2048 2048x6144; do
      for t in 1 4; do
        cool
        state
        echo "gemm ty=$ty shape=$shape T=$t sweep"
        taskset -c "${cpus[$t]}" $P gemm --ty $ty --rows "${shape%x*}" --cols "${shape#*x}" --tokens 512 \
          -t "$t" -r 3 --ms 300 "${sweep[@]}"
        state
      done
    done
    for shape in 2048x2048 1024x2048; do
      for t in 1 4; do
        cool
        state
        echo "gemm ty=$ty shape=$shape T=$t tiles"
        taskset -c "${cpus[$t]}" $P gemm --ty $ty --rows "${shape%x*}" --cols "${shape#*x}" --tokens 512 \
          -t "$t" -r 3 --ms 300 "${tiles[@]}"
        state
      done
    done
    echo "== GEMM thread scaling and grids, default blocking"
    for shape in 6144x2048 2048x6144 2048x2048 1024x2048; do
      cool
      state
      for t in 1 2 3 4; do
        echo "gemm ty=$ty shape=$shape T=$t default"
        taskset -c "${cpus[$t]}" $P gemm --ty $ty --rows "${shape%x*}" --cols "${shape#*x}" --tokens 512 -t "$t" -r 3 --ms 300
      done
      for g in 2x2 1x4; do
        echo "gemm ty=$ty shape=$shape T=4 grid=$g"
        taskset -c "${cpus[4]}" $P gemm --ty $ty --rows "${shape%x*}" --cols "${shape#*x}" --tokens 512 -t 4 -r 3 --ms 300 --grid $g
      done
      state
    done
  done
fi

if want gemv; then
  echo "== GEMV layout x backing (151936 x 2048 Q8_0, the 1.7B head), pinned"
  mkdir -p "$BACKING"
  for t in 1 2 3 4; do
    for lm in packed:anon stored:anon packed:file stored:file stored:file packed:file stored:anon packed:anon; do
      layout=${lm%:*} mem=${lm#*:}
      [[ $mem == file ]] && mem=file:$BACKING
      cool
      state
      echo "gemv layout=$layout mem=${lm#*:} T=$t"
      taskset -c "${cpus[$t]}" $P gemv --ty q8_0 -t "$t" -r 5 --layout "$layout" --mem "$mem"
      state
    done
  done
fi

if want backing; then
  echo "== decode backing A/B, 1.7B Q8_0 tg64 -r 3: repacked anon, repacked file, --no-repack (file-mapped GGUF)"
  mkdir -p "$BACKING"
  for t in 1 2 3 4; do
    for b in anon file norepack norepack file anon; do
      case $b in
        anon) extra=(--repack-backing anon) ;;
        file) extra=(--repack-backing "file:$BACKING") ;;
        norepack) extra=(--no-repack) ;;
      esac
      cool
      state
      echo "flags: T=$t backing=$b"
      taskset -c "${cpus[$t]}" $P bench -m "$MODELS/qwen3-1.7b-q8_0.gguf" -p 0 -n 64 -r 3 -t "$t" -o jsonl "${extra[@]}"
      state
    done
  done
fi

if want pp; then
  echo "== pp512 smoke, 1.7B: default GEMM at T=1..4; at T=4 the M6 GEMV path, the six tiles and two grids"
  for q in q8_0 q4_0; do
    M=$MODELS/qwen3-1.7b-$q.gguf
    for t in 1 2 3 4; do
      cool
      state
      echo "flags: q=$q T=$t default"
      taskset -c "${cpus[$t]}" $P bench -m "$M" -p 512 -n 0 -r 2 -t "$t" -o jsonl
      state
    done
    cool
    state
    echo "flags: q=$q T=4 gemm-min-tokens=0 (M6 path)"
    taskset -c "${cpus[4]}" $P bench -m "$M" -p 512 -n 0 -r 1 -t 4 -o jsonl --gemm-min-tokens 0
    state
    for gm in 1 2 3; do
      for pn in 1 2; do
        cool
        state
        echo "flags: q=$q T=4 blocking=$gm,$pn,64,64"
        taskset -c "${cpus[4]}" $P bench -m "$M" -p 512 -n 0 -r 2 -t 4 -o jsonl --gemm-blocking "$gm,$pn,64,64"
        state
      done
    done
    for g in 2x2 1x4; do
      cool
      state
      echo "flags: q=$q T=4 grid=$g"
      taskset -c "${cpus[4]}" $P bench -m "$M" -p 512 -n 0 -r 2 -t 4 -o jsonl --gemm-grid $g
      state
    done
  done
fi

if want prof; then
  echo "== prefill per-op profile, 1.7B pp512 (prof build; timers on), T=1 and T=4"
  for q in q8_0 q4_0; do
    for t in 1 4; do
      cool
      state
      echo "flags: q=$q T=$t prof"
      taskset -c "${cpus[$t]}" $PROF bench -m "$MODELS/qwen3-1.7b-$q.gguf" -p 512 -n 0 -r 1 -t "$t" -o jsonl --prof
      state
    done
  done
fi

if want llama; then
  echo "== llama.cpp 1.7B Q8_0 pp512 at T=3 and T=4 (M1 anomaly: 42.3 at T=4 vs 59.6 at T=3)"
  args=(-fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -p 512 -n 0 -r 3 -o jsonl)
  echo "-- llama-bench options that may bear on it:"
  "$LD" --help 2>&1 | grep -i -E 'repack|extra|poll|prio|numa|mmap|op-offload' || true
  norepack=()
  if "$LD" --help 2>&1 | grep -q -- '--no-repack'; then norepack=(--no-repack 1); fi
  timer=()
  [[ -x /usr/bin/time ]] && timer=(/usr/bin/time -v)
  for build in default pthread; do
    LB=$LD env=(OMP_PROC_BIND=close OMP_PLACES=cores)
    [[ $build == pthread ]] && LB=$LP env=()
    for t in 3 4 4 3; do
      for v in plain poll0 norepack; do
        case $v in
          plain) extra=() ;;
          poll0) extra=(--poll 0) ;;
          norepack)
            ((${#norepack[@]})) || continue
            extra=("${norepack[@]}")
            ;;
        esac
        cool
        state
        echo "llama build=$build q=q8_0 T=$t variant=$v"
        env "${env[@]}" taskset -c "${cpus[$t]}" "${timer[@]}" "$LB" -m "$MODELS/qwen3-1.7b-q8_0.gguf" -t "$t" "${args[@]}" "${extra[@]}" 2>&1 |
          grep -E '^\{|Maximum resident|Elapsed|Percent of CPU' || true
        state
      done
    done
    for t in 3 4; do
      cool
      state
      echo "llama build=$build q=q4_0 T=$t variant=plain (control)"
      env "${env[@]}" taskset -c "${cpus[$t]}" "$LB" -m "$MODELS/qwen3-1.7b-q4_0.gguf" -t "$t" "${args[@]}" 2>&1 | grep -E '^\{' || true
      state
    done
  done
fi
echo "== done"
