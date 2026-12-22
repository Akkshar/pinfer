#!/bin/bash
# Keep a quality run under the Pi's soft temperature limit: pause (SIGSTOP) the running
# engine at HOT, continue it (SIGCONT) at COOL. It changes when the work runs, not what it
# computes. No sudo. Start it next to m8-chain.sh; it ends with the chain and always
# continues what it paused.
#   m8-pace.sh <chain pid> <log>
set -u
CHAIN=$1 LOG=$2
HOT=${HOT:-78000} COOL=${COOL:-68000}
ZONE=${ZONE:-/sys/class/thermal/thermal_zone0/temp}
PAT=${PAT:-"^$HOME/pi-infer/(llama.cpp/build-default/bin/llama-perplexity|m8/pinfer-musl) "}
paused=0 n=0 total=0 t0=0 hold=
say() { echo "$(date -u +%FT%TZ) $*" >>"$LOG"; }
go() {
  pkill -CONT -f -- "$PAT"
  if ((paused)); then paused=0 n=$((n + 1)) total=$((total + $(date +%s) - t0)); fi
}
trap 'go; say "pace end: $n pauses, $total s paused"' EXIT
trap 'exit 130' INT TERM HUP
say "pace start: chain $CHAIN, pause at $HOT, continue at $COOL"
while kill -0 "$CHAIN" 2>/dev/null; do
  t=$(<"$ZONE")
  if ((paused)); then
    # a pause never lasts over 3 min, so a stuck sensor cannot hang the run
    if ((t <= COOL || $(date +%s) - t0 >= 180)); then go; ((n % 20)) || say "$n pauses, $total s"; fi
  elif ((t >= HOT)) && pkill -STOP -f -- "$PAT"; then
    paused=1 t0=$(date +%s)
  fi
  sleep 1
done
