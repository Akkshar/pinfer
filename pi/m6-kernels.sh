#!/usr/bin/env bash
# On the Pi, after pi/m6-deploy.sh (M6 Window A): NEON == scalar on the A76,
# Q4_0 and Q8_0 GEMV GB/s per thread count, the prefetch distance sweep, the
# T=1..4 decode smoke on the 1.7B Q4_0, the per-op profile, and a short
# fusion pre-screen. About 35 minutes. Stages can be picked:
#
#   STAGES="tests gemv ahead smoke prof prescreen" ~/pi-infer/bin/pi-lock run pi-infer "M6 window A" -- ~/pi-infer/m6/m6-kernels.sh
#
# Every timed line is bracketed by temperature and throttle readings; a run at
# 75 C or above, or with a throttle bit newly set, does not count (METHOD.md).
set -euo pipefail
cd "$HOME/pi-infer/m6"
STAGES=${STAGES:-"tests gemv ahead smoke prof prescreen"}
M17=$HOME/pi-infer/models/qwen3-1.7b-q4_0.gguf
P=./pinfer-musl
PROF=./pinfer-musl-prof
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
trap 'sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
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

if want gemv; then
  echo "== GEMV throughput (151936 x 2048, the 1.7B output head), pinned"
  for ty in q4_0 q8_0; do
    for t in 1 2 3 4; do
      cool
      state
      echo "ty=$ty T=$t"
      taskset -c "${cpus[$t]}" $P gemv --ty $ty -t "$t" -r 5
      state
    done
  done
fi

if want ahead; then
  echo "== Q4_0 prefetch distance (PINFER_Q4_AHEAD bytes), GEMV 151936 x 2048"
  for t in 1 2; do
    for a in 0 256 512 1024 2048; do
      cool
      echo "ahead=$a T=$t"
      PINFER_Q4_AHEAD=$a taskset -c "${cpus[$t]}" $P gemv --ty q4_0 -t "$t" -r 5
    done
  done
fi

if want smoke; then
  echo "== decode smoke, 1.7B Q4_0 tg64 -r 3: fuse none and all, T=1..4"
  for t in 1 2 3 4; do
    for f in none all; do
      cool
      state
      echo "flags: T=$t fuse=$f"
      taskset -c "${cpus[$t]}" $P bench -m "$M17" -p 0 -n 64 -r 3 -t "$t" -o jsonl --fuse $f
      state
    done
  done
fi

if want prof; then
  echo "== per-op profile, 1.7B Q4_0 tg64 (prof build; timers on)"
  for t in 1 2 3 4; do
    for f in none all; do
      cool
      state
      echo "flags: T=$t fuse=$f"
      taskset -c "${cpus[$t]}" $PROF bench -m "$M17" -p 0 -n 64 -r 1 -t "$t" -o jsonl --fuse $f --greedy --prof
      state
    done
  done
fi

if want prescreen; then
  T=${PRESCREEN_T:-2}
  echo "== fusion pre-screen, 1.7B Q4_0 tg64 -r 5 greedy, T=$T, ABBA order"
  for f in none norm_quant qkv gate_up rope_kv head all all head rope_kv gate_up qkv norm_quant none; do
    cool
    state
    echo "flags: T=$T fuse=$f"
    taskset -c "${cpus[$T]}" $P bench -m "$M17" -p 0 -n 64 -r 5 -t "$T" -o jsonl --fuse $f --greedy
    state
  done
fi
echo "== done"
