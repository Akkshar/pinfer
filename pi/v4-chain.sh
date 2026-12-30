#!/usr/bin/env bash
# On the Pi, started by pi/v4-queue.sh: wait for the booked slot, then run a campaign's stages, each
# under the pi-lock: v4p (docs/campaign-v4p.md) or, with CAMPAIGN=v4g, v4g (docs/campaign-v4g.md). The clock, lock and pre-flight parts are m9-chain.sh's.
#
#   v4-chain.sh <start_s> <latest_s> <stop_by_s> <laptop_ms_at_launch> <pi_uptime_ms_at_launch> <spec:git:blob>...
#
# All times are laptop UTC (the Pi clock is wrong); the last two numbers before the specs tie it to the Pi's
# uptime, which no clock step can move. STAGES picks stages; the order is fixed:
#   check  unit tests, and this binary's output against the laptop's (v4-check.sh). Nothing is measured until
#          it has passed for exactly the binary that is installed.
#   pilot  pilot-v4p. A heat, throttle or clock reason, or an incomplete pilot, ends the campaign here.
#   day1   results-v4p-day1, only after a clean pilot.
#   day2   results-v4p-day2, at least 12 h after day 1's last run, so never in the same chain. v4g's may follow
#          directly, in a chain of its own (METHOD.md §13, changed on 2026-12-31).
# v4g measures the binaries that v4p installed and checked. Its check stage compares generation with the fusions on
# (v4-check.sh fused), and each of its days has two parts, -tg128 and then -d2048.
# A day starts only on a quiet kernel log, and one that was cut off can go on only within 12 h of its first run.
set -u
cd ~ || exit 1
START_S=$1 LATEST_S=$2 STOP_S=$3 LAPTOP_MS=$4 PI_MS0=$5
shift 5
STAGES=${STAGES:?}
MARGIN_S=240 # the runner plans to be done this long before the stop-by time, at which it is killed
KERNEL=6.12.105-lab+
FAN=${FAN:-/sys/class/thermal/cooling_device0/cur_state}
GOV=${GOV:-/sys/devices/system/cpu/cpufreq/policy0/scaling_governor}
LOCK_POLL_S=${LOCK_POLL_S:-300} QUIET_POLL_S=${QUIET_POLL_S:-60}
V4=pi-infer/m9v4 V3=pi-infer/m9v3
# Campaign v3's pinfer-musl, as every v3 manifest records it. Its COMMIT file says a2f0660, the commit that froze v3's
# specs: the engine source there is 891e21e's, byte for byte.
OLD_SHA=${OLD_SHA:-66e0ca1d36f2b219983bebb29c9b6d5ea8a3beda588d7f63b3d4d99b2f553d7d}
GAP_S=$((12 * 3600)) DAY_GAP_S=$GAP_S
# HERE: this script and v4-check.sh. PARTS, RUNS, NEED: a day's specs, their runs, and the minutes a fresh one needs.
C=${CAMPAIGN:-v4p}
case $C in
v4p) HERE=$V4 L=pi-infer/logs/v4-chain.log CHECKS=(tests same) PILOT_RUNS=24 PARTS=("") RUNS=(160) NEED=("${NEED_DAY:-125}") ;;
# The first part needs the time of the whole day; the second may start late, and go on in a later slot.
v4g) HERE=pi-infer/v4g L=pi-infer/logs/v4g-chain.log CHECKS=(fused) PILOT_RUNS=12 PARTS=(-tg128 -d2048) RUNS=(160 80) NEED=("${NEED_DAY:-310}" 20) DAY_GAP_S=0 ;;
*) echo "unknown campaign: $C" >&2; exit 2 ;;
esac
declare -A GIT BLOB
for r in "$@"; do
  IFS=: read -r n g b <<<"$r"
  GIT[$n]=$g BLOB[$n]=$b
done
up_ms() { local u _; read -r u _ </proc/uptime; echo $((${u%.*} * 1000 + 10#${u#*.} * 10)); }
laptop_ms() { echo $((LAPTOP_MS + $(up_ms) - PI_MS0)); }
now() { echo $(($(laptop_ms) / 1000)); }
iso() { date -u -d "@$1" +%FT%TZ; }
say() { echo "$(iso "$(now)") $*" >>"$L"; }
stop() { say "$*"; exit 1; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
left() { echo $(((STOP_S - $(now)) / 60)); }

# One chain at a time. (The sleeps close fd 9: an orphaned one must not hold the lock.)
exec 9>"$V4/chain.lock"
if command -v flock >/dev/null && ! flock -n 9; then stop "GIVE UP: another chain is running or waiting"; fi
say "chain start, pid $$; start $(iso "$START_S"), latest $(iso "$LATEST_S"), stop by $(iso "$STOP_S"); stages: $STAGES"

runs() { grep -a '"warmup":false' "pi-infer/runs/$1/runs.jsonl" 2>/dev/null; }
valid() { runs "$1" | grep -ac '"valid":true'; }
hot() { grep -aoE '"reasons":\[[^]]*\]' "pi-infer/runs/$1/runs.jsonl" 2>/dev/null | grep -cE 'throttled_now|sticky_new|temp_max|start_temp|clock_dip|canary_p'; }
# started <spec> first|last: when its first or last run started, in laptop seconds; nothing if it has none.
started() {
  local ms
  ms=$(grep -aoE '"laptop_utc_ms_est":[0-9]+' "pi-infer/runs/$1/runs.jsonl" 2>/dev/null | cut -d: -f2 | sort -n | if [ "$2" = first ]; then head -n 1; else tail -n 1; fi)
  [ -n "$ms" ] && echo $((ms / 1000))
}
sha() { sha256sum <"$1" 2>/dev/null | cut -c1-64; }
# Has exactly the installed binary passed the campaign's output checks?
checked() {
  local f new
  new=$(sha "$V4/pinfer-musl")
  for f in "$V4/SAME" $([ "$C" = v4p ] || echo "$HERE/SAME-FUSED"); do [ -s "$f" ] && [ "$(cat "$f")" = "$new" ] || return 1; done
}
# day_valid <day>: its valid runs, or nothing more than needed: a part counts only up to its own number of runs.
day_valid() {
  local i v n=0
  for i in "${!PARTS[@]}"; do v=$(valid "results-$C-$1${PARTS[$i]}"); n=$((n + (v < RUNS[i] ? v : RUNS[i]))); done
  echo $n
}
DAY_RUNS=0
for i in "${RUNS[@]}"; do DAY_RUNS=$((DAY_RUNS + i)); done
# day_started <day> first|last: the same as started, over the day's parts.
day_started() {
  local p
  for p in "${PARTS[@]}"; do started "results-$C-$1$p" "$2"; done | sort -n | if [ "$2" = first ]; then head -n 1; else tail -n 1; fi
}

# rules <time>: may the wanted stages run at that time? Asked when queued, with the booked start, so that a
# wrong queue shows at once, and again right before each campaign.
rules() {
  local d t
  want day1 && want day2 && stop "GIVE UP: day 1 and day 2 can't share a chain; queue day 2 once day 1 is complete"
  want check || checked || stop "GIVE UP: the installed binary has no passed output check; queue the check stage first"
  # The engine before the change is campaign v3's own binary, the one that passed M9's output check.
  [[ $(sha "$V3/pinfer-musl") == "$OLD_SHA" && $(cat "$V3/SAME" 2>/dev/null) == "$OLD_SHA" ]] ||
    stop "GIVE UP: $V3 doesn't hold campaign v3's checked binary (${OLD_SHA:0:12})"
  (($(hot pilot-$C) == 0)) || stop "GIVE UP: pilot-$C has $(hot pilot-$C) runs with a heat, throttle or clock reason; what happens next is the user's decision"
  if want pilot; then
    (($(valid pilot-$C) < PILOT_RUNS)) || stop "GIVE UP: pilot-$C is already complete; queue without the pilot stage"
  elif want day1 || want day2; then
    (($(valid pilot-$C) >= PILOT_RUNS)) || stop "GIVE UP: pilot-$C has $(valid pilot-$C) of $PILOT_RUNS valid runs; a day needs a clean pilot first"
  fi
  for d in day1 day2; do
    want $d || continue
    (($(day_valid $d) < DAY_RUNS)) || stop "GIVE UP: results-$C-$d is already complete"
    t=$(day_started $d first)
    [ -z "$t" ] || (($1 - t < GAP_S)) || stop "GIVE UP: results-$C-$d began at $(iso "$t"), more than 12 h before; it would no longer be one day"
  done
  if want day2; then
    (($(day_valid day1) >= DAY_RUNS)) || stop "GIVE UP: day 1 has $(day_valid day1) of $DAY_RUNS valid runs; day 2 comes after it"
    t=$(day_started day1 last)
    (($1 - t >= DAY_GAP_S)) || stop "GIVE UP: day 1's last run was at $(iso "$t"); day 2 can start at $(iso $((t + DAY_GAP_S)))"
  fi
}
rules "$START_S"
while (($(now) < START_S)); do sleep $((START_S - $(now))) 9>&-; done
until pi-infer/bin/pi-lock status >/dev/null; do
  (($(now) + LOCK_POLL_S > LATEST_S)) && stop "GIVE UP: the lock is still held at the latest start; nothing was run"
  say "lock held, waiting"
  sleep "$LOCK_POLL_S" 9>&-
done

# Pre-flight, read-only. A preset sticky throttle bit would hide a new one, so the word must be 0x0: that
# takes a reboot, which this script never does.
bad=()
[ -e "$FAN" ] || bad+=("no fan device")
sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | grep -q '^benchmode: off' || bad+=("benchmode is not off")
gov=$(cat "$GOV" 2>/dev/null)
[ "$gov" = ondemand ] || bad+=("governor ${gov:-unreadable}, want ondemand")
[ "$(uname -r)" = "$KERNEL" ] || bad+=("kernel $(uname -r), want $KERNEL")
throttled() { vcgencmd get_throttled 2>&1 | cut -d= -f2; }
[ "$(throttled)" = 0x0 ] || bad+=("throttled=$(throttled), want 0x0")
((${#bad[@]})) && stop "GIVE UP: $(IFS=';'; echo "${bad[*]}"); nothing was run"
rules "$(now)"
say "pre-flight ok, starting; commit $(cat $V4/COMMIT), boot $(cat /proc/sys/kernel/random/boot_id 2>/dev/null)"

# campaign <spec>: one session. Sets SUMMARY to the runner's last line. A session ended by a signal ends the
# chain, so whoever killed it has the Pi. The kernel lines written meanwhile go into the log.
campaign() {
  local n=$1 log t0 up rc
  [ "$(throttled)" = 0x0 ] || stop "STOP: throttled=$(throttled) before $n, want 0x0; a reboot is needed first"
  log=pi-infer/logs/$n-$(date -u +%Y%m%dT%H%M%SZ).log
  t0=$(now) up=$(($(up_ms) / 1000)) rc=0
  timeout "$((STOP_S - $(now)))" $V4/pinfer-lab campaign run "pi-infer/campaigns/$n.toml" --spec-git "${GIT[$n]}" \
    --spec-blob-sha256 "${BLOB[$n]}" --laptop-utc "$(laptop_ms)" --stop-by "$(((STOP_S - MARGIN_S) * 1000))" \
    --lock-wait-min 30 >"$log" 2>&1 || rc=$?
  SUMMARY=$(grep -E "$n s[0-9]+: " "$log" | tail -n 1)
  say "$n rc=$rc $(($(now) - t0))s log=$log: ${SUMMARY:-no summary}"
  say "$n: $($HERE/v4-check.sh count "$up" 2>&1)"
  if [[ $SUMMARY == *"(signal)"* ]] || ((rc >= 124)); then stop "STOP: $n was ended by a signal"; fi
  ((rc == 0)) || stop "STOP: $n failed"
}

if want check; then
  (($(left) >= 15)) || stop "GIVE UP: $(left) min left, the check needs 15"
  for s in "${CHECKS[@]}"; do
    log=pi-infer/logs/v4-check-$s-$(date -u +%Y%m%dT%H%M%SZ).log
    rc=0
    timeout "$((STOP_S - $(now)))" pi-infer/bin/pi-lock run pi-infer "$C $s" -- $HERE/v4-check.sh $s >"$log" 2>&1 || rc=$?
    say "check $s rc=$rc log=$log: $(tail -n 1 "$log")"
    ((rc == 0)) || stop "STOP: the check did not pass; nothing was measured"
  done
  checked || stop "STOP: the check left no matching SAME; nothing was measured"
fi

if want pilot; then
  (($(left) >= ${NEED_PILOT:-35})) || stop "GIVE UP: $(left) min left, the pilot needs ${NEED_PILOT:-35}"
  campaign pilot-$C
  h=$(hot pilot-$C)
  if ((h > 0)) || [[ $SUMMARY != *", complete" ]] || (($(valid pilot-$C) < PILOT_RUNS)); then
    stop "STOP: pilot not clean ($h runs with a heat, throttle or clock reason, $(valid pilot-$C) of $PILOT_RUNS valid); no day was started"
  fi
fi

# quiet: waits up to QUIET_TRIES polls for a quiet kernel log. One that can't be read (exit 2) won't get better.
quiet() {
  local out rc i
  for ((i = 1; ; i++)); do
    rc=0
    out=$($HERE/v4-check.sh quiet 2>&1) || rc=$?
    ((rc == 0)) && { say "$out"; return; }
    ((rc == 1 && i < ${QUIET_TRIES:-15})) || stop "STOP: $out; the day was not started"
    say "$out; waiting"
    sleep "$QUIET_POLL_S" 9>&-
  done
}

for d in day1 day2; do
  want $d || continue
  for i in "${!PARTS[@]}"; do
    n=results-$C-$d${PARTS[$i]} need=${NEED[$i]}
    (($(valid "$n") < RUNS[i])) || continue
    [ -s "pi-infer/runs/$n/runs.jsonl" ] && need=20
    # A later part never runs before an earlier one is complete.
    (($(left) >= need)) || { say "SKIP $n: $(left) min left, needs $need"; break; }
    done=
    while (($(left) >= 20)); do
      quiet
      campaign "$n"
      attempts=$(runs "$n" | wc -l) invalid=$(runs "$n" | grep -ac '"valid":false')
      say "$n so far: $invalid invalid of $attempts attempts"
      ((invalid * 10 <= attempts)) || stop "STOP: more than 10 % of the attempts are invalid"
      [[ $SUMMARY == *", complete" ]] && { done=1; break; }
      [[ $SUMMARY == *"(stop_by)"* ]] && break
      if ! [[ $SUMMARY =~ this\ session\ ([0-9]+)\ valid ]] || ((BASH_REMATCH[1] == 0)); then
        stop "STOP: the session added no valid run"
      fi
    done
    [ "$done" ] || break
  done
done
say "chain end"
