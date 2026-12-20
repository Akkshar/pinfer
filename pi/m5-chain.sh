#!/usr/bin/env bash
# On the Pi, started by pi/m5-queue.sh: sleep until the booked slot, then run
# M5's two measurements. Only bash runs while it waits, so no binary under
# ~/pi-infer is held busy for another session.
#
#   m5-chain.sh <wait_s> <laptop_ms_at_launch> <pi_ms_at_launch> <spec-git> <spec-blob-sha256>
set -u
cd ~
WAIT_S=$1 LAPTOP_MS=$2 PI_MS0=$3 GIT=$4 BLOB=$5
L=pi-infer/logs/m5-chain.log
ts() { date -u +%FT%TZ; }
stamp() { date -u +%Y%m%dT%H%M%SZ; }
echo "$(ts) chain start, pid $$, sleeping ${WAIT_S}s" >>$L
sleep "$WAIT_S"

# pi-lock refuses at once when held; give the holder 30 minutes.
for _ in $(seq 60); do
  pi-infer/bin/pi-lock status >/dev/null && break
  sleep 30
done
log=pi-infer/logs/m5-kernels-$(stamp).log
pi-infer/bin/pi-lock run pi-infer "M5 kernels" -- pi-infer/m5/m5-kernels.sh >"$log" 2>&1
rc=$?
echo "$(ts) kernels rc=$rc log=$log" >>$L
if ((rc == 3)); then
  echo "$(ts) chain end: unit tests failed on the A76, no decode campaign" >>$L
  exit 0
fi

lap=$((LAPTOP_MS + $(date +%s%3N) - PI_MS0))
log=pi-infer/logs/m5-decode-$(stamp).log
pi-infer/bin/pinfer-lab campaign run pi-infer/campaigns/m5-decode.toml --spec-git "$GIT" \
  --spec-blob-sha256 "$BLOB" --laptop-utc "$lap" --lock-wait-min 30 >"$log" 2>&1
echo "$(ts) decode rc=$? log=$log" >>$L
echo "$(ts) chain end" >>$L
