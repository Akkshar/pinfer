#!/usr/bin/env bash
# On the Pi: after a cut-off chain, finish one block in the time added to the window.
#
#   m8-finish.sh <wait_s> <budget_min> <quant>
#
# After the wait it starts m8-chain.sh for that quant, unless the block is already complete,
# never started, or a stop rule ended a start of either block. If the lock is held then, it gives up:
# the budget is counted for a start right after the wait.
set -u
cd ~ || exit 1
WAIT_S=$1 BUDGET_MIN=$2 q=$3
out=pi-infer/runs/m8-quality/$q
say() { echo "$(date -u +%FT%TZ) finish $q: $*"; }
say "pid $$, waiting ${WAIT_S}s, then at most $BUDGET_MIN min"
sleep "$WAIT_S"
grep -qs "block $q COMPLETE" "$out/block.log" && { say "already complete, nothing to do"; exit 0; }
[[ -s $out/block.log ]] || { say "GIVE UP: the block never started"; exit 1; }
grep -qs "STOP RULE" pi-infer/runs/m8-quality/*/pace-*.log &&
  { say "GIVE UP: a stop rule ended an earlier start"; exit 1; }
exec pi-infer/m8/m8-chain.sh 0 "$(date +%s)" "$BUDGET_MIN" "$q"
