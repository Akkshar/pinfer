#!/usr/bin/env bash
# On the Pi, started by pi/m8-queue.sh: sleep until the booked slot, then run
# M8's blocks one after another, each under its own pi-lock.
#
#   m8-chain.sh <wait_s> <latest_start_epoch_s> <budget_min> <quant>...
#
# After the sleep it checks ~/pi-lock every 15 minutes and starts when it is
# free; if it is still held at <latest_start> it gives up. The budget counts
# from the real start and cuts off whatever is running. A block that fails
# stops the chain. Queue the same quant again to finish an interrupted block.
set -u
cd ~ || exit 1
WAIT_S=$1 LATEST=$2 BUDGET_MIN=$3
shift 3
say() { echo "$(date -u +%FT%TZ) $*"; }
say "chain start, pid $$, blocks: $*; sleeping ${WAIT_S}s, latest start $(date -u -d "@$LATEST" +%FT%TZ), budget $BUDGET_MIN min"
sleep "$WAIT_S"
until pi-infer/bin/pi-lock status >/dev/null; do
  if (($(date +%s) + 900 > LATEST)); then
    say "GIVE UP: the lock is still held at the latest start; nothing was run"
    exit 0
  fi
  say "lock held, waiting 15 min"
  sleep 900
done
# Pre-flight (read-only), as in M7: the fan must exist and benchmode must be off.
if [ ! -e /sys/class/thermal/cooling_device0/cur_state ] ||
  ! sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | grep -q '^benchmode: off'; then
  say "GIVE UP: no fan cooling_device0, or a stale benchmode state; nothing was run"
  exit 1
fi
[ "$(uname -r)" = 6.12.105-lab+ ] || { say "GIVE UP: kernel $(uname -r)"; exit 1; }
DEADLINE=$(($(date +%s) + BUDGET_MIN * 60))
for q in "$@"; do
  say "block $q"
  pi-infer/bin/pi-lock run pi-infer "M8 quality $q until $(date -d "@$DEADLINE" +%H:%M)" -- \
    pi-infer/m8/m8-block.sh "$q" "$DEADLINE"
  rc=$?
  say "block $q rc=$rc"
  ((rc == 0)) || { say "STOP"; exit 1; }
done
say "chain end"
