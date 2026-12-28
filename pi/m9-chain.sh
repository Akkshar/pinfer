#!/usr/bin/env bash
# On the Pi, started by pi/m9-queue.sh: wait for the booked slot, then run M9's
# campaigns one after another, each under the pi-lock (METHOD.md §9, §11).
#
#   m9-chain.sh <start_s> <latest_s> <stop_by_s> <laptop_ms_at_launch> <pi_uptime_ms_at_launch> <spec:git:blob>...
#
# All times are laptop UTC (the Pi clock is wrong); the last two numbers before
# the specs tie it to the Pi's uptime, which no clock step can move. Order:
#   check   unit tests, and the output of this binary on 1-4 threads against campaign
#           v2's, byte for byte (m9-extras.sh). No campaign starts until it has passed
#           for exactly the binary that is installed.
#   pilot   pilot-v3: the hottest block A cells at the campaign's own gates. Any
#           heat, throttle or clock reason in it, or an incomplete pilot, and
#           blocks A and B don't run; the data is left for the user. The stages
#           after them don't depend on it and have their own checks.
#   a, b    results-v3a (1.7B), results-v3b (0.6B): sessions of at most 170 min,
#           resumed by run id, until complete or out of time. More than 10 %
#           invalid attempts after a session ends the chain (PLAN.md R3).
#   extras  the per-op profile and the load times
#   d2048   pilot-v3-d2048, for blocks C and D only
#   d, c    results-v3d-d2048 (0.6B), results-v3c-d2048 (1.7B). They need a finished
#           pilot-v3-d2048 without a heat, throttle or clock reason, and specs that
#           were frozen after it, so they are queued in a later chain than d2048.
#           After a pilot that failed on heat alone they run with T = 1-2 only
#           (METHOD.md §11).
#   e       results-v3e-fa-d2048, llama.cpp with flash attention off. It needs what
#           c and d need, no heat reason in the pilot (it runs at T = 3), and a
#           complete block C, which may have run in the same chain.
#   f, g    results-v3f-fa-tg128 and results-v3g-fa-pp512, the same question for short
#           prompts (METHOD.md §11). They repeat cells of a and b, so they need no pilot.
# STAGES picks stages; the order is fixed. It needs the laptop only at launch, so
# STAGES=b can be queued for a night slot. A reboot of the Pi ends a waiting chain.
set -u
cd ~ || exit 1
START_S=$1 LATEST_S=$2 STOP_S=$3 LAPTOP_MS=$4 PI_MS0=$5
shift 5
STAGES=${STAGES:-"pilot a b extras"}
# The runner plans to be done this long before the stop-by time, at which it is killed.
MARGIN_S=240
KERNEL=6.12.105-lab+
FAN=${FAN:-/sys/class/thermal/cooling_device0/cur_state}
GOV=${GOV:-/sys/devices/system/cpu/cpufreq/policy0/scaling_governor}
LOCK_POLL_S=${LOCK_POLL_S:-300}
M9=pi-infer/m9v3
L=pi-infer/logs/m9-chain.log
declare -A GIT BLOB
for r in "$@"; do
  IFS=: read -r n g b <<<"$r"
  GIT[$n]=$g BLOB[$n]=$b
done
up_ms() { local u _; read -r u _ </proc/uptime; echo $((${u%.*} * 1000 + 10#${u#*.} * 10)); }
laptop_ms() { echo $((LAPTOP_MS + $(up_ms) - PI_MS0)); }
now() { echo $(($(laptop_ms) / 1000)); }
ts() { date -u -d "@$(now)" +%FT%TZ; }
say() { echo "$(ts) $*" >>"$L"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
# Minutes left before the stop-by time.
left() { echo $(((STOP_S - $(now)) / 60)); }

# One chain at a time: two would take turns on one campaign.
# (The sleeps close fd 9: an orphaned one must not hold the lock.)
exec 9>"$M9/chain.lock"
if command -v flock >/dev/null && ! flock -n 9; then
  say "GIVE UP: another chain is running or waiting"
  exit 1
fi
say "chain start, pid $$; start $(date -u -d "@$START_S" +%FT%TZ), latest $(date -u -d "@$LATEST_S" +%FT%TZ), stop by $(date -u -d "@$STOP_S" +%FT%TZ); stages: $STAGES"
# Count records of a campaign whose reasons match an extended regex.
reasons() { grep -aoE '"reasons":\[[^]]*\]' "pi-infer/runs/$1/runs.jsonl" 2>/dev/null | grep -cE "$2"; }
CLOCK='throttled_now|sticky_new|clock_dip|canary_p'
HEAT="temp_max|start_temp|$CLOCK"

# The pilot's records decide before any waiting, so a wrong queue shows at once.
# The runner resumes by run id: a finished pilot would run nothing and pass, and
# leaving the stage out must not get a block past a hot or unfinished pilot.
PILOT_RUNS=18
pilot_valid=$(grep -a '"warmup":false' pi-infer/runs/pilot-v3/runs.jsonl 2>/dev/null | grep -ac '"valid":true')
pilot_hot=$(reasons pilot-v3 "$HEAT")
if ((pilot_hot > 0)) && { want pilot || want a || want b; }; then
  say "GIVE UP: pilot-v3 has $pilot_hot runs with a heat, throttle or clock reason; no block may start"
  exit 1
elif want pilot && ((pilot_valid >= PILOT_RUNS)); then
  say "GIVE UP: pilot-v3 is already complete; queue without the pilot stage"
  exit 1
elif ! want pilot && { want a || want b; } && ((pilot_valid < PILOT_RUNS)); then
  say "GIVE UP: pilot-v3 has $pilot_valid of $PILOT_RUNS valid runs; a block needs a clean pilot first"
  exit 1
fi
# The same for blocks C and D and their own pilot.
deep_valid=$(grep -a '"warmup":false' pi-infer/runs/pilot-v3-d2048/runs.jsonl 2>/dev/null | grep -ac '"valid":true')
deep_hot=$(reasons pilot-v3-d2048 "$HEAT")
deep_clock=$(reasons pilot-v3-d2048 "$CLOCK")
# Do all queued specs of C, D and E leave out T = 3?
two_threads() {
  local b f
  want e && return 1  # T = 3 only
  for b in c d; do
    want "$b" || continue
    f=pi-infer/campaigns/results-v3$b-d2048.toml
    [ "$(grep -E '^ *threads *=' "$f" 2>/dev/null)" = "threads = [1, 2]" ] || return 1
  done
}
if want c || want d || want e; then
  if ((deep_clock > 0)); then
    say "GIVE UP: pilot-v3-d2048 has $deep_clock runs with a throttle or clock reason; C, D and E may not run"
    exit 1
  elif ((deep_hot > 0)); then
    two_threads || {
      say "GIVE UP: pilot-v3-d2048 has $deep_hot runs with a heat reason; blocks C and D may run with T = 1-2 only, E not at all"
      exit 1
    }
    say "pilot-v3-d2048 has $deep_hot runs with a heat reason: T = 1-2 only"
  elif ((deep_valid < PILOT_RUNS)); then
    say "GIVE UP: pilot-v3-d2048 has $deep_valid of $PILOT_RUNS valid runs; blocks C, D and E need it clean first"
    exit 1
  fi
fi
if want d2048 && ((deep_valid >= PILOT_RUNS)); then
  say "GIVE UP: pilot-v3-d2048 is already complete; queue without the d2048 stage"
  exit 1
fi
# The check leaves the sha256 of the binary it passed.
checked() { [ -s "$M9/SAME" ] && [ "$(cat "$M9/SAME")" = "$(sha256sum <"$M9/pinfer-musl" | cut -c1-64)" ]; }
if ! want check && ! checked && { want pilot || want a || want b || want extras || want d2048 || want c || want d || want e || want f || want g; }; then
  say "GIVE UP: the installed binary has no passed output check; queue the check stage first"
  exit 1
fi
while (($(now) < START_S)); do sleep $((START_S - $(now))) 9>&-; done
until pi-infer/bin/pi-lock status >/dev/null; do
  if (($(now) + LOCK_POLL_S > LATEST_S)); then
    say "GIVE UP: the lock is still held at the latest start; nothing was run"
    exit 0
  fi
  say "lock held, waiting"
  sleep "$LOCK_POLL_S" 9>&-
done

# Pre-flight, read-only. A preset sticky throttle bit would hide a new one from
# validity gate 2, so the word must be 0x0: that takes a reboot, which this
# script never does.
bad=()
[ -e "$FAN" ] || bad+=("no fan device")
sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | grep -q '^benchmode: off' || bad+=("benchmode is not off")
# Benchmode restores the governor it found, so one that another project's cut-off
# run left behind would stay after ours and be taken for the normal state.
gov=$(cat "$GOV" 2>/dev/null)
[ "$gov" = ondemand ] || bad+=("governor ${gov:-unreadable}, want ondemand")
[ "$(uname -r)" = "$KERNEL" ] || bad+=("kernel $(uname -r), want $KERNEL")
throttled() { vcgencmd get_throttled 2>&1 | cut -d= -f2; }
thr=$(throttled)
[ "$thr" = 0x0 ] || bad+=("throttled=$thr, want 0x0")
if ((${#bad[@]})); then
  say "GIVE UP: $(IFS=';'; echo "${bad[*]}"); nothing was run"
  exit 1
fi
# Again, hours after it was queued: this binary, not the one that waited here then.
if ! want check && ! checked; then
  say "GIVE UP: the installed binary is no longer the one that passed the output check; nothing was run"
  exit 1
fi
say "pre-flight ok, starting; commit $(cat $M9/COMMIT), boot $(cat /proc/sys/kernel/random/boot_id 2>/dev/null)"

# campaign <spec>: one session. Sets SUMMARY to the runner's last line. It does
# not start under a throttle bit. If the runner is still there at the stop-by
# time it gets a SIGTERM: it then turns benchmode off and frees the lock. A
# session ended by any signal ends the chain, so whoever kills it has the Pi.
campaign() {
  local n=$1 log t0 rc thr
  thr=$(throttled)
  [ "$thr" = 0x0 ] || { say "STOP: throttled=$thr before $n, want 0x0; a reboot is needed first"; exit 1; }
  log=pi-infer/logs/$n-$(date -u +%Y%m%dT%H%M%SZ).log
  t0=$(now)
  timeout "$((STOP_S - $(now)))" $M9/pinfer-lab campaign run "pi-infer/campaigns/$n.toml" --spec-git "${GIT[$n]}" \
    --spec-blob-sha256 "${BLOB[$n]}" --laptop-utc "$(laptop_ms)" --stop-by "$(((STOP_S - MARGIN_S) * 1000))" \
    --lock-wait-min 30 >"$log" 2>&1
  rc=$?
  SUMMARY=$(grep -E "$n s[0-9]+: " "$log" | tail -1)
  say "$n rc=$rc $(($(now) - t0))s log=$log: ${SUMMARY:-no summary}"
  if [[ $SUMMARY == *"(signal)"* ]] || ((rc >= 124)); then
    say "STOP: $n was ended by a signal"
    exit 1
  fi
  return $rc
}

if want check; then
  log=pi-infer/logs/m9-extras-check-$(date -u +%Y%m%dT%H%M%SZ).log
  rc=0
  STAGES="tests same" timeout "$((STOP_S - $(now)))" pi-infer/bin/pi-lock run pi-infer "M9 check" -- $M9/m9-extras.sh >"$log" 2>&1 || rc=$?
  say "check rc=$rc log=$log: $(grep -c '^SAME ' "$log") same, $(grep -c '^DIFFERENT ' "$log") different"
  if ((rc != 0)) || grep -qE '^test result: FAILED|panicked' "$log" || ! checked; then
    say "STOP: the check did not pass; no campaign was started"
    exit 1
  fi
fi

clean=1
if want pilot; then
  campaign pilot-v3 || { say "STOP: the pilot failed"; exit 1; }
  h=$(reasons pilot-v3 "$HEAT")
  if ((h > 0)) || [[ $SUMMARY != *", complete" ]] || ! grep -qE 'campaign ([0-9]+)/\1 valid' <<<"$SUMMARY"; then
    say "pilot not clean ($h runs with a heat, throttle or clock reason): blocks A and B are not started"
    clean=0
  fi
fi

# block <spec> <minutes a first session needs>: sessions until it is complete or
# the time is up. A block already begun resumes with any 20 minutes.
block() {
  local n=$1 need=$2 attempts invalid
  [ -s "pi-infer/runs/$n/runs.jsonl" ] && need=20
  if (($(left) < need)); then
    say "SKIP $n: $(left) min left, needs $need"
    return 0
  fi
  while (($(left) >= 20)); do
    campaign "$n" || { say "STOP: $n failed"; exit 1; }
    attempts=$(grep -ac '"warmup":false' "pi-infer/runs/$n/runs.jsonl")
    invalid=$(grep -a '"warmup":false' "pi-infer/runs/$n/runs.jsonl" | grep -ac '"valid":false')
    say "$n so far: $invalid invalid of $attempts attempts"
    if ((invalid * 10 > attempts)); then
      say "STOP: more than 10 % of the attempts are invalid"
      exit 1
    fi
    [[ $SUMMARY == *", complete" ]] && return 0
    # Out of time rather than stuck: the later stages have their own checks.
    [[ $SUMMARY == *"(stop_by)"* ]] && return 0
    if ! [[ $SUMMARY =~ this\ session\ ([0-9]+)\ valid ]] || ((BASH_REMATCH[1] == 0)); then
      say "STOP: the session added no valid run"
      exit 1
    fi
  done
}

# A block is begun only if it can be finished in this slot: A needs about 5 h,
# B 1.8 h (METHOD.md §9, §11). So a late start that is too short for A still gives B.
((clean)) && want a && block results-v3a "${NEED_A:-310}"
((clean)) && want b && block results-v3b "${NEED_B:-125}"

if want extras; then
  for s in prof:25 load:30; do
    thr=$(throttled)
    [ "$thr" = 0x0 ] || { say "SKIP extras ${s%:*}: throttled=$thr"; continue; }
    if (($(left) >= ${s#*:})); then
      log=pi-infer/logs/m9-extras-${s%:*}-$(date -u +%Y%m%dT%H%M%SZ).log
      STAGES=${s%:*} timeout "$(($(left) * 60))" pi-infer/bin/pi-lock run pi-infer "M9 ${s%:*}" -- $M9/m9-extras.sh >"$log" 2>&1
      rc=$?
      say "extras ${s%:*} rc=$rc log=$log"
      ((rc >= 124)) && { say "STOP: extras ${s%:*} was ended by a signal"; exit 1; }
    else
      say "SKIP extras ${s%:*}: $(left) min left, needs ${s#*:}"
    fi
  done
fi

# Last: it may overheat the board and leave a sticky throttle bit, and nothing
# more could then run before a reboot. It never affects blocks A and B.
if want d2048; then
  if (($(left) >= 25)); then
    campaign pilot-v3-d2048 || say "pilot-v3-d2048 failed"
    say "pilot-v3-d2048: $(reasons pilot-v3-d2048 "$HEAT") runs with a heat, throttle or clock reason; throttled=$(throttled). A failure postpones blocks C and D only"
  else
    say "SKIP pilot-v3-d2048: $(left) min left, needs 25"
  fi
fi

# D before C: it is the shorter one. The minutes are estimates from blocks A and
# B; NEED_C and NEED_D replace them once the pilot has given real times.
want d && block results-v3d-d2048 "${NEED_D:-330}"
want c && block results-v3c-d2048 "${NEED_C:-515}"
if want e; then
  done_c=$(grep -a '"warmup":false' pi-infer/runs/results-v3c-d2048/runs.jsonl 2>/dev/null | grep -ac '"valid":true')
  if ((done_c >= ${RUNS_C:-180})); then
    block results-v3e-fa-d2048 "${NEED_E:-110}"
  else
    say "SKIP results-v3e-fa-d2048: block C has $done_c of ${RUNS_C:-180} valid runs"
  fi
fi
want f && block results-v3f-fa-tg128 "${NEED_F:-90}"
want g && block results-v3g-fa-pp512 "${NEED_G:-90}"
say "chain end"
