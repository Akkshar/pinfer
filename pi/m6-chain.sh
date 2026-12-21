#!/usr/bin/env bash
# On the Pi, started by pi/m6-queue.sh: sleep until the booked slot, then run
# M6's campaigns one after another, each under the pi-lock. Only bash runs
# while it waits, so no binary under ~/pi-infer is held busy for another session.
#
#   m6-chain.sh <wait_s> <latest_start_epoch_s> <budget_min> <laptop_ms_at_launch> <pi_ms_at_launch> <spec:git:blob>...
#
# After the sleep it checks ~/pi-lock every 15 minutes (pi-lock status, which
# reads nothing else) and starts when the lock is free; if it is still held at
# <latest_start>, it gives up and logs it (the fallback window applies). Stages
# that do not fit in <budget_min> minutes from the real start are skipped.
#
# Order: the done test first (m6-decode, with its ceilings), then the fusion
# A/B, the 0.6B table, the Q8_0 check, and the NUMA experiments last. A stage
# is skipped if its estimated time does not fit in the budget.
set -u
cd ~
WAIT_S=$1 LATEST=$2 BUDGET_MIN=$3 LAPTOP_MS=$4 PI_MS0=$5
shift 5
declare -A GIT BLOB
for r in "$@"; do
  IFS=: read -r n g b <<<"$r"
  GIT[$n]=$g BLOB[$n]=$b
done
L=pi-infer/logs/m6-chain.log
ts() { date -u +%FT%TZ; }
stamp() { date -u +%Y%m%dT%H%M%SZ; }
echo "$(ts) chain start, pid $$, sleeping ${WAIT_S}s, latest start $(date -u -d "@$LATEST" +%FT%TZ), budget ${BUDGET_MIN} min" >>$L
sleep "$WAIT_S"

# pi-lock refuses at once when held; look again every 15 minutes.
until pi-infer/bin/pi-lock status >/dev/null; do
  if (($(date +%s) + 900 > LATEST)); then
    echo "$(ts) GIVE UP: the lock is still held at the latest start; nothing was run" >>$L
    exit 0
  fi
  echo "$(ts) lock held, waiting 15 min" >>$L
  sleep 900
done
DEADLINE=$(($(date +%s) + BUDGET_MIN * 60))
echo "$(ts) lock free, starting; stages must end by $(date -u -d "@$DEADLINE" +%FT%TZ)" >>$L

# stage <spec name> <estimated minutes>
campaign() {
  local n=$1 est=$2
  if (($(date +%s) + est * 60 > DEADLINE)); then
    echo "$(ts) SKIP $n: $est min does not fit before the deadline" >>$L
    return
  fi
  local lap=$((LAPTOP_MS + $(date +%s%3N) - PI_MS0))
  local log=pi-infer/logs/$n-$(stamp).log
  pi-infer/bin/pinfer-lab campaign run "pi-infer/campaigns/$n.toml" --spec-git "${GIT[$n]}" \
    --spec-blob-sha256 "${BLOB[$n]}" --laptop-utc "$lap" --lock-wait-min 30 >"$log" 2>&1
  echo "$(ts) $n rc=$? log=$log" >>$L
}

campaign m6-decode 45
campaign m6-fusion 38
campaign m6-decode-06b 12
campaign m6-q8 12
if (($(date +%s) + 14 * 60 <= DEADLINE)); then
  log=pi-infer/logs/m6-numa-$(stamp).log
  pi-infer/m6/m6-numa.sh >"$log" 2>&1
  echo "$(ts) numa rc=$? log=$log" >>$L
else
  echo "$(ts) SKIP numa: 14 min does not fit before the deadline" >>$L
fi
echo "$(ts) chain end" >>$L
