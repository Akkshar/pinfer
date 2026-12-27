#!/usr/bin/env bash
# On the Pi, in ~/pi-infer/m9v3: which functions does llama.cpp spend its time in while it generates, from an empty
# cache and after a 2048-token prompt? A diagnosis for docs/writeup-1.md §9, one run per case; no speed is taken from it.
#
#   ~/pi-infer/bin/pi-lock run pi-infer "M9 llama.cpp profile" -- ~/pi-infer/m9v3/m9-llama-profile.sh
#
# The pthread build with the campaign's settings (f16 cache, T=3 on CPUs 1-3) and gen-profile.py, which samples it from
# CPU 0. First 4 models x 2 depths with flash attention on, the default (12-15 minutes, an estimate). Then depth 2048
# with it off (extra test E found that faster), each only if it starts within BUDGET seconds of the script's start.
set -euo pipefail
cd "${PROFILE_DIR:-$HOME/pi-infer/m9v3}"
MODELS=${MODELS_DIR:-$HOME/pi-infer/models}
LP=${LLAMA_BENCH:-$HOME/pi-infer/llama.cpp/build-pthread/bin/llama-bench}
TEMP=${TEMP_FILE:-/sys/class/thermal/thermal_zone0/temp}
OUT=${OUT_DIR:-llama-profile}
read -ra NAMES <<<"${NAMES:-qwen3-0.6b-q8_0 qwen3-0.6b-q4_0 qwen3-1.7b-q8_0 qwen3-1.7b-q4_0}"
BUDGET=${BUDGET:-1020}
temp() { cat "$TEMP"; }
thr() { vcgencmd get_throttled | cut -d= -f2; }
cool() { for _ in $(seq 120); do (($(temp) <= 55000)) && return 0; sleep 5; done; echo "warning: still $(temp) mC"; }

for f in ./gen-profile.py "$LP"; do [[ -r $f ]] || { echo "missing: $f"; exit 2; }; done
for m in "${NAMES[@]}"; do [[ -r $MODELS/$m.gguf ]] || { echo "missing: $m"; exit 2; }; done
[[ $(thr) == 0x0 ]] || { echo "throttled before the start"; exit 4; }
mkdir -p "$OUT"
pid=
trap '[[ -z $pid ]] || kill "$pid" 2>/dev/null || true; sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
trap 'exit 143' INT TERM HUP
sudo -n /usr/local/sbin/pinfer-benchmode on
uname -r; date -Is; sha256sum "$LP" ./gen-profile.py
cases=()
for m in "${NAMES[@]}"; do cases+=("$m 0 on" "$m 2048 on"); done
for m in "${NAMES[@]}"; do cases+=("$m 2048 off"); done
for c in "${cases[@]}"; do
  read -r m d fa <<<"$c"
  name=$m-d$d; [[ $fa == on ]] || name+=-fa-off
  cool
  [[ $fa == on ]] || ((SECONDS < BUDGET)) || { echo "== $name skipped: $SECONDS s since the start"; continue; }
  echo "== $name, $(temp) mC, $SECONDS s"
  taskset -c 0 python3 ./gen-profile.py "$OUT/$name.json" -- taskset -c 1,2,3 "$LP" -m "$MODELS/$m.gguf" -t 3 -p 0 -n 128 \
    -d "$d" -fa "$fa" -ctk f16 -ctv f16 -b 2048 -ub 512 -r 1 -o jsonl --progress &
  pid=$! peak=0
  while kill -0 "$pid" 2>/dev/null; do
    x=$(temp); ((x > peak)) && peak=$x
    # Before the firmware's 80 C limit, whose throttle bit would stay until a reboot.
    ((x >= 77500)) && { echo "KILLED at $x mC"; kill "$pid" 2>/dev/null || true; }
    sleep 0.5
  done
  rc=0; wait "$pid" || rc=$?
  pid=
  echo "rc=$rc peak=$peak mC throttled=$(thr)"
  [[ $rc == 0 && $(thr) == 0x0 ]] || exit 5
done
echo "all done"
