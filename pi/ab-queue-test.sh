#!/usr/bin/env bash
# Test ab-queue.sh, prefill-ab.sh and pi-lock on any Linux, with stand-ins for
# the Pi's commands (about 40 s). Never on the Pi itself.
#
#   bash pi/ab-queue-test.sh [stops]      stops: how many runs to cut off (40)
set -u
SRC=$(cd "$(dirname "$0")" && pwd)
STOPS=${1:-40}
[[ -e /usr/local/sbin/pinfer-benchmode ]] && { echo "this is the Pi, stopping"; exit 2; }
ROOT=$(mktemp -d); trap 'rm -rf "$ROOT"' EXIT
# setup <dir>: a home directory with the scripts, stand-in commands and binaries
setup() {
  local T=$1 A=$1/pi-infer/ab-prefill m b k
  mkdir -p "$A" "$T"/fake "$T"/pi-infer/{bin,m9,models}
  cp "$SRC/pi-lock" "$T/pi-infer/bin/"; cp "$SRC/ab-queue.sh" "$A/"
  sed "s#/sys/class/thermal/thermal_zone0/temp#$T/temp#; s/sleep 5;/sleep 0.05;/" "$SRC/prefill-ab.sh" >"$A/prefill-ab.sh"
  echo 50000 >"$T/temp"; echo ondemand >"$T/gov"; echo x | tee "$T/pi-infer/m9/COMMIT" "$T/pi-infer/m9/pinfer-musl" "$A/COMMITS" >/dev/null
  printf '#!/bin/bash\n[[ $2 == *benchmode ]] || exit 1\nsleep 0.03\n[[ $3 == on ]] && echo performance >%s/gov || echo ondemand >%s/gov\n' "$T" "$T" >"$T/fake/sudo"
  printf '#!/bin/bash\necho throttled=${THR:-0x0}\n' >"$T/fake/vcgencmd"
  printf '#!/bin/bash\necho 6.12.105-lab+\n' >"$T/fake/uname"
  printf '#!/bin/bash\nshift 2; exec "$@"\n' >"$T/fake/taskset"
  for m in 1.7b-q8_0 1.7b-q4_0 0.6b-q8_0 0.6b-q4_0; do echo >"$T/pi-infer/models/qwen3-$m.gguf"; done
  for b in gaps fma fast; do printf '#!/bin/bash\nsleep ${SLOW:-0.1}\necho "{\\"avg_ts\\": 10}"\n' >"$A/pinfer-$b"; done
  for k in kernels model; do printf '#!/bin/bash\necho "test result: ok"\n' >"$A/test-pinfer-$k"; done
  chmod +x "$T"/fake/* "$T/pi-infer/bin/pi-lock" "$A"/*
  (cd "$A" && sha256sum pinfer-* test-* >SHA256SUMS)
}
# queue <dir> <three times>: with whatever THR, SLOW, ROUNDS the caller set
queue() {
  local T=$1; shift
  HOME=$T PI_LOCK=$T/pi-lock PATH=$T/fake:$PATH GOV=$T/gov POLL=1 MIN_LEFT=${MIN_LEFT:-1} STAGES="tests fpp ftg" COOL=57000 "$T/pi-infer/ab-prefill/ab-queue.sh" "$@"
}
fails=0
check() { if eval "$2"; then echo "ok    $1"; else echo "FAIL  $1"; tail -3 "$A/ab-queue.log"; fails=$((fails + 1)); fi; }
clean() { [[ $(cat "$T/gov") == ondemand && ! -e $T/pi-lock ]] && ! pgrep -f "$T/" >/dev/null; }
log() { grep -q "$1" "$A/ab-queue.log"; }
new() { T=$ROOT/$1 A=$ROOT/$1/pi-infer/ab-prefill; setup "$T"; }

new normal; ROUNDS=1 queue "$T" 1 5 60
check "a normal run: 18 runs, clean" 'log "ended, exit 0" && [[ $(grep -c "^RUN" "$A/ab.log") == 18 ]] && clean'
new held; echo "project-c x y" >"$T/pi-lock"; queue "$T" 0 2 60
check "lock held: gives up, leaves the lock" 'log "GIVE UP: lock" && [[ $(cat "$T/pi-lock") == "project-c x y" && ! -e $A/ab.log ]]'
new late; echo "project-c x y" >"$T/pi-lock"; (sleep 2; rm "$T/pi-lock") & ROUNDS=1 queue "$T" 0 6 60
check "lock freed late: runs" 'log "ended, exit 0" && clean'
new hot; THR=0x4 queue "$T" 0 1 60
check "throttled: gives up" 'log "GIVE UP: throttled" && [[ ! -e $A/ab.log ]] && clean'
new changed; echo x >>"$A/pinfer-fma"; queue "$T" 0 1 60
check "a changed file: gives up" 'log "GIVE UP: a file" && [[ ! -e $A/ab.log ]] && clean'
new short; MIN_LEFT=1800 queue "$T" 0 1 1799
check "too little time left: gives up" 'log "GIVE UP: only" && [[ ! -e $A/ab.log ]] && clean'

# The time limit at many moments: benchmode must be off, by prefill-ab.sh itself
# (the safety net in ab-queue.sh must not have been needed), and nothing left.
stop() {
  local T=$ROOT/stop$1; setup "$T"
  sleep "0.$(printf %02d $((RANDOM % 100)))"
  SLOW=0.$((RANDOM % 9 + 1)) queue "$T" 0 1 $((2 + $1 % 3))
}
for ((i = 0; i < STOPS; i += 10)); do
  for ((j = i; j < i + 10 && j < STOPS; j++)); do stop $j & done; wait
done
left=0 net=0 other=0
for ((i = 0; i < STOPS; i++)); do
  T=$ROOT/stop$i A=$T/pi-infer/ab-prefill
  clean || left=$((left + 1)); log "still on" && net=$((net + 1)); log "ended, exit 124" || other=$((other + 1))
done
check "$STOPS stops at the time limit: $left not clean, $net needed the safety net, $other did not end by the limit" '((left + net + other == 0))'
((fails == 0)) && echo "all passed" || { echo "$fails failed"; exit 1; }
