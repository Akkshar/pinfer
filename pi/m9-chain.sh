#!/usr/bin/env bash
# On the Pi, started by pi/m9-queue.sh: wait for the booked slot, then run M9's
# campaigns one after another, each under the pi-lock (METHOD.md §9).
#
#   m9-chain.sh <start_s> <latest_s> <stop_by_s> <laptop_ms_at_launch> <pi_ms_at_launch> <spec:git:blob>...
#
# All times are laptop UTC (the Pi clock is wrong); the last two numbers before
# the specs give the offset. Order:
#   1. pilot-m9: the hottest results-v1 cells at the campaign's own gates. Any
#      heat, throttle or clock reason in it, or an incomplete pilot, ends the
#      chain: nothing else runs, and the data is left for the user.
#   2. results-v1, in sessions of at most 170 min, until it is complete or the
#      stop-by time comes. Each session resumes the campaign by run id. More than
#      10 % invalid attempts after a session ends the chain (PLAN.md R3).
#   3. If time is left: pilot-m9-d2048, then the profile and load-time extras.
# STAGES picks stages, e.g. STAGES="results" in a later slot of the same boot.
set -u
cd ~ || exit 1
START_S=$1 LATEST_S=$2 STOP_S=$3 LAPTOP_MS=$4 PI_MS0=$5
shift 5
STAGES=${STAGES:-"pilot results d2048 extras"}
KERNEL=6.12.105-lab+
FAN=${FAN:-/sys/class/thermal/cooling_device0/cur_state}
LOCK_POLL_S=${LOCK_POLL_S:-300}
M9=pi-infer/m9
L=pi-infer/logs/m9-chain.log
declare -A GIT BLOB
for r in "$@"; do
  IFS=: read -r n g b <<<"$r"
  GIT[$n]=$g BLOB[$n]=$b
done
laptop_ms() { echo $((LAPTOP_MS + $(date +%s%3N) - PI_MS0)); }
now() { echo $(($(laptop_ms) / 1000)); }
ts() { date -u -d "@$(now)" +%FT%TZ; }
say() { echo "$(ts) $*" >>"$L"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
# Minutes left before the stop-by time.
left() { echo $(((STOP_S - $(now)) / 60)); }

say "chain start, pid $$; start $(date -u -d "@$START_S" +%FT%TZ), latest $(date -u -d "@$LATEST_S" +%FT%TZ), stop by $(date -u -d "@$STOP_S" +%FT%TZ); stages: $STAGES"
while (($(now) < START_S)); do sleep $((START_S - $(now))); done
until pi-infer/bin/pi-lock status >/dev/null; do
  if (($(now) + LOCK_POLL_S > LATEST_S)); then
    say "GIVE UP: the lock is still held at the latest start; nothing was run"
    exit 0
  fi
  say "lock held, waiting"
  sleep "$LOCK_POLL_S"
done

# Pre-flight, read-only. A preset sticky throttle bit would hide a new one from
# validity gate 2, so the word must be 0x0: that takes a reboot, which this
# script never does.
bad=()
[ -e "$FAN" ] || bad+=("no fan device")
sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | grep -q '^benchmode: off' || bad+=("benchmode is not off")
[ "$(uname -r)" = "$KERNEL" ] || bad+=("kernel $(uname -r), want $KERNEL")
thr=$(vcgencmd get_throttled 2>&1 | cut -d= -f2)
[ "$thr" = 0x0 ] || bad+=("throttled=$thr, want 0x0")
if ((${#bad[@]})); then
  say "GIVE UP: $(IFS=';'; echo "${bad[*]}"); nothing was run"
  exit 1
fi
say "pre-flight ok, starting; commit $(cat $M9/COMMIT), boot $(cat /proc/sys/kernel/random/boot_id 2>/dev/null)"

# campaign <spec>: one session. Sets SUMMARY to the runner's last line.
campaign() {
  local n=$1 log t0 rc
  log=pi-infer/logs/$n-$(date -u +%Y%m%dT%H%M%SZ).log
  t0=$(now)
  $M9/pinfer-lab campaign run "pi-infer/campaigns/$n.toml" --spec-git "${GIT[$n]}" \
    --spec-blob-sha256 "${BLOB[$n]}" --laptop-utc "$(laptop_ms)" --stop-by "$((STOP_S * 1000))" \
    --lock-wait-min 30 >"$log" 2>&1
  rc=$?
  SUMMARY=$(grep -E "$n s[0-9]+: " "$log" | tail -1)
  say "$n rc=$rc $(($(now) - t0))s log=$log: ${SUMMARY:-no summary}"
  return $rc
}
# Count records of a campaign whose reasons match an extended regex.
reasons() { grep -oE '"reasons":\[[^]]*\]' "pi-infer/runs/$1/runs.jsonl" 2>/dev/null | grep -cE "$2"; }
HEAT='throttled_now|sticky_new|temp_max|start_temp|clock_dip|canary_p'

if want pilot; then
  campaign pilot-m9 || { say "STOP: the pilot failed"; exit 1; }
  h=$(reasons pilot-m9 "$HEAT")
  if ((h > 0)) || [[ $SUMMARY != *", complete" ]] || ! grep -qE 'campaign ([0-9]+)/\1 valid' <<<"$SUMMARY"; then
    say "STOP: pilot not clean ($h runs with a heat, throttle or clock reason); results-v1 was not started"
    exit 1
  fi
fi

if want results; then
  while (($(left) >= 20)); do
    campaign results-v1 || { say "STOP: results-v1 failed"; exit 1; }
    attempts=$(grep -c '"warmup":false' pi-infer/runs/results-v1/runs.jsonl)
    invalid=$(grep '"warmup":false' pi-infer/runs/results-v1/runs.jsonl | grep -c '"valid":false')
    say "results-v1 so far: $invalid invalid of $attempts attempts"
    if ((invalid * 10 > attempts)); then
      say "STOP: more than 10 % of the attempts are invalid"
      exit 1
    fi
    if ! [[ $SUMMARY =~ this\ session\ ([0-9]+)\ valid ]] || ((BASH_REMATCH[1] == 0)); then
      say "STOP: the session added no valid run"
      break
    fi
    [[ $SUMMARY == *", complete" ]] && break
  done
fi

if want d2048; then
  if (($(left) >= 25)); then
    campaign pilot-m9-d2048 || say "pilot-m9-d2048 failed; carrying on"
  else
    say "SKIP pilot-m9-d2048: $(left) min left, needs 25"
  fi
fi

if want extras; then
  for s in prof:20 load:25; do
    if (($(left) >= ${s#*:})); then
      log=pi-infer/logs/m9-extras-${s%:*}-$(date -u +%Y%m%dT%H%M%SZ).log
      STAGES=${s%:*} pi-infer/bin/pi-lock run pi-infer "M9 ${s%:*}" -- $M9/m9-extras.sh >"$log" 2>&1
      say "extras ${s%:*} rc=$? log=$log"
    else
      say "SKIP extras ${s%:*}: $(left) min left, needs ${s#*:}"
    fi
  done
fi
say "chain end"
