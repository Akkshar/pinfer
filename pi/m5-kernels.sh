#!/usr/bin/env bash
# On the Pi, after pi/m5-deploy.sh: NEON == scalar on the A76, Q8_0 GEMV GB/s
# per thread count, and repack on/off on the 1.7B decode. About 8 minutes.
#
#   ~/pi-infer/bin/pi-lock run pi-infer "M5 kernels" -- ~/pi-infer/m5/m5-kernels.sh
#
# Every timed line is bracketed by temperature and throttle readings; a run at
# 75 C or above, or with a throttle bit newly set, does not count (§4.3).
set -euo pipefail
cd "$HOME/pi-infer/m5"
M=$HOME/pi-infer/models/qwen3-1.7b-q8_0.gguf
temp() { cat /sys/class/thermal/thermal_zone0/temp; }
state() { echo "state temp_mC=$(temp) throttled=$(vcgencmd get_throttled | cut -d= -f2)"; }
cool() {
  for _ in $(seq 120); do
    (($(temp) < 55000)) && return 0
    sleep 5
  done
  echo "did not cool below 55 C in 10 minutes" >&2
  return 1
}

sudo -n /usr/local/sbin/pinfer-benchmode on
trap 'sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
uname -r
state

echo "== unit tests on the A76"
for t in ./test-*; do
  echo "-- $t"
  "$t" --quiet 2>&1 | tail -3
done

echo "== GEMV throughput (151936 x 2048, the 1.7B output head)"
for t in 1 2 3 4; do
  cool
  state
  ./pinfer-musl gemv -t "$t" -r 5
  state
done

echo "== repack A/B, 1.7B Q8_0 tg64"
for t in 3 4; do
  for flags in "" --no-repack; do
    cool
    state
    echo "flags: T=$t ${flags:-repack}"
    # shellcheck disable=SC2086
    ./pinfer-musl bench -m "$M" -p 0 -n 64 -r 2 -t "$t" -o jsonl $flags
    state
  done
done
echo "== done"
