#!/usr/bin/env bash
# Laptop test of pi/m9-chain.sh with a fake Pi (fake runner, vcgencmd, sudo, uname):
# which stages run, and what stops the chain. Needs bash and coreutils only.
#   bash pi/m9-chain-test.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

# scenario <name> <throttle word> <minutes to stop-by> <expected order of runs> <expected log text> [env...]
scenario() {
  local name=$1 thr=$2 mins=$3 want=$4 text=$5
  shift 5
  local H=$T/$name
  mkdir -p "$H/bin" "$H/pi-infer/"{bin,m9v3,logs,runs,campaigns}
  cp "$here/m9-chain.sh" "$here/pi-lock" "$H/pi-infer/m9v3/"
  cp "$here/pi-lock" "$H/pi-infer/bin/"
  echo deadbeef >"$H/pi-infer/m9v3/COMMIT"
  touch "$H/fan"
  echo ondemand >"$H/gov"
  # The word becomes 0xe0000 once a stand-in run has set $HOME/hot.
  printf '#!/bin/sh\n[ -e "$HOME/hot" ] && echo throttled=0xe0000 || echo throttled=%s\n' "$thr" >"$H/bin/vcgencmd"
  printf '#!/bin/sh\necho benchmode: off\n' >"$H/bin/sudo"
  printf '#!/bin/sh\necho 6.12.105-lab+\n' >"$H/bin/uname"
  echo binary >"$H/pi-infer/m9v3/pinfer-musl"
  sha256sum <"$H/pi-infer/m9v3/pinfer-musl" | cut -c1-64 >"$H/pi-infer/m9v3/SAME"
  cat >"$H/pi-infer/m9v3/m9-extras.sh" <<'X'
#!/bin/sh
echo "extras:$STAGES" >>"$HOME/order"
cd "$HOME/pi-infer/m9v3" || exit 1
case $STAGES in *same*)
  echo "test result: ${UNIT:-ok}. 28 passed"
  [ -n "$CHECK_BAD" ] && { echo "DIFFERENT m T=2"; exit 3; }
  [ -n "$CHECK_SILENT" ] || sha256sum <pinfer-musl | cut -c1-64 >SAME ;;
esac
exit ${EXTRAS_RC:-0}
X
  # The fake runner: a block completes in its second session unless told otherwise.
  cat >"$H/pi-infer/m9v3/pinfer-lab" <<'R'
#!/usr/bin/env bash
n=$(basename "$3" .toml)
echo "$n" >>"$HOME/order"
[[ " $* " == *" --stop-by $WANT_STOP_BY "* && " $* " == *" --spec-git g-$n "* ]] || { echo "bad arguments: $*"; exit 1; }
d=$HOME/pi-infer/runs/$n; mkdir -p "$d"
rec() { echo "{\"verdict\":{\"flags\":[],\"reasons\":[$1],\"valid\":$2},\"warmup\":false}" >>"$d/runs.jsonl"; }
k=$(grep -c "^$n$" "$HOME/order")
case $n in
  pilot-v3)
    # LATE: done 2 s after the planned end. HANG: never done, ends only when told to.
    [[ -n ${LATE:-} ]] && while (($(date +%s) < WANT_STOP_BY / 1000 + 2)); do sleep 0.2; done
    if [[ -n ${HANG:-} ]]; then
      trap 'echo "$n s01: ended (signal) $(($(date +%s) - WANT_STOP_BY / 1000)) s after the planned end; campaign 0/12 valid"; exit 0' TERM
      sleep 60 & wait
    fi
    [[ -n ${PILOT_STICKY:-} ]] && touch "$HOME/hot"
    [[ -n ${PILOT_REASON:-} ]] && rec "\"$PILOT_REASON\"" false
    rec "" true
    echo "$n s01: ended (complete); this session 12 valid / 0 invalid; campaign 12/12 valid, complete" ;;
  results-v3*)
    [[ -n ${FAIL_A:-} ]] && { echo "$n s01: error (disk full); this session 3 valid / 0 invalid; campaign 3/240 valid"; exit 1; }
    for _ in 1 2 3 4 5; do rec "" true; done
    [[ -n ${BAD_RESULTS:-} ]] && rec '"busy_cpus:0.9"' false
    [[ -n ${SIGNAL:-} ]] && { echo "$n s01: ended (signal); this session 9 valid / 0 invalid; campaign 9/240 valid"; exit 0; }
    [[ -n ${STICKY:-} ]] && touch "$HOME/hot"
    [[ -n ${NO_TIME:-} ]] && { echo "$n s02: ended (stop_by); this session 0 valid / 0 invalid; campaign 200/240 valid"; exit 0; }
    if ((k == 1)); then echo "$n s01: ended (block_cap); this session 120 valid / 0 invalid; campaign 120/240 valid"
    else echo "$n s02: ended (complete); this session 120 valid / 0 invalid; campaign 240/240 valid, complete"; fi ;;
  *) echo "$n s01: ended (complete); this session 12 valid / 0 invalid; campaign 12/12 valid, complete" ;;
esac
R
  chmod +x "$H"/bin/* "$H"/pi-infer/{bin,m9v3}/*
  : >"$H/order"
  begun() { # <campaign> <valid runs>
    mkdir -p "$H/pi-infer/runs/$1"
    for _ in $(seq "$2"); do echo '{"verdict":{"reasons":[],"valid":true},"warmup":false}'; done >"$H/pi-infer/runs/$1/runs.jsonl"
  }
  local v secs=$((mins * 60)) start=0 first=
  for v in "$@"; do
    [[ $v == SECS=* ]] && secs=${v#*=}
    [[ $v == START=* ]] && start=${v#*=}
    [[ $v == FIRST=* ]] && first=${v#*=}
    [[ $v == UNCHECKED=* ]] && rm -f "$H/pi-infer/m9v3/SAME"
    [[ $v == OTHER_BINARY=* ]] && echo newer >"$H/pi-infer/m9v3/pinfer-musl"
    # Another binary is installed while the chain waits for its start.
    # After the chain's first look at the binary, which follows its start line (slowly, when many scenarios run at once).
    [[ $v == SWAP=* ]] && (until grep -qs "chain start" "$H/pi-infer/logs/m9-chain.log"; do sleep 0.2; done; sleep 12; echo newer >"$H/pi-infer/m9v3/pinfer-musl") &
    [[ $v == BEGUN=* ]] && begun "${v#*=}" 1
    # A pilot from an earlier slot: how many valid runs, and one invalid run's reason.
    [[ $v == PILOT_DONE=* ]] && begun pilot-v3 "${v#*=}"
    [[ $v == GOVERNOR=* ]] && echo "${v#*=}" >"$H/gov"
    [[ $v == DEEP_DONE=* ]] && begun pilot-v3-d2048 "${v#*=}"
    [[ $v == DEEP_WAS=* ]] && echo "{\"verdict\":{\"reasons\":[\"${v#*=}\"],\"valid\":false},\"warmup\":false}" >>"$H/pi-infer/runs/pilot-v3-d2048/runs.jsonl"
    # The threads of a spec: SPEC=<block>:<list>.
    [[ $v == SPEC=* ]] && { v=${v#*=}; printf 'n = 10\n\n[matrix]\nthreads = %s\n' "${v#*:}" >"$H/pi-infer/campaigns/results-v3${v%%:*}-d2048.toml"; }
    [[ $v == PILOT_WAS=* ]] && echo "{\"verdict\":{\"reasons\":[\"${v#*=}\"],\"valid\":false},\"warmup\":false}" >>"$H/pi-infer/runs/pilot-v3/runs.jsonl"
  done
  # chain <start in s> <latest in s> <lock poll s>: runs it in place of this shell.
  chain() {
    local s ms up
    s=$(date +%s) ms=$(date +%s%3N)
    read -r up _ </proc/uptime
    up=$((${up%.*} * 1000 + 10#${up#*.} * 10))
    exec env HOME="$H" PATH="$H/bin:$PATH" FAN="$H/fan" GOV="$H/gov" LOCK_POLL_S="$3" WANT_STOP_BY="$(((s + secs - 240) * 1000))" "${@:4}" \
      bash "$H/pi-infer/m9v3/m9-chain.sh" "$((s + $1))" "$((s + $2))" "$((s + secs))" "$ms" "$up" \
      pilot-v3:g-pilot-v3:b results-v3a:g-results-v3a:b results-v3b:g-results-v3b:b pilot-v3-d2048:g-pilot-v3-d2048:b \
      results-v3c-d2048:g-results-v3c-d2048:b results-v3d-d2048:g-results-v3d-d2048:b \
      results-v3e-fa-d2048:g-results-v3e-fa-d2048:b \
      results-v3f-fa-tg128:g-results-v3f-fa-tg128:b results-v3g-fa-pp512:g-results-v3g-fa-pp512:b
  }
  # FIRST: an earlier chain waits for its start or for the lock; it is alive, or
  # it was killed and only its sleep is left.
  if [[ -n $first ]]; then
    local pid wait_for="chain start" at=40
    [[ $first == lock-killed ]] && { echo "project-b now test" >"$H/pi-lock"; wait_for="lock held, waiting" at=0; }
    (chain "$at" 90 40 "$@") &
    pid=$!
    for _ in $(seq 100); do grep -qs "$wait_for" "$H/pi-infer/logs/m9-chain.log" && break; sleep 0.1; done
    sleep 0.5
    [[ $first == *-killed ]] && kill -9 "$pid"
    rm -f "$H/pi-lock"
  fi
  (chain "$start" "$((start + 2))" 1 "$@") || true
  [[ $first == alive ]] && kill -9 "$pid"
  local got
  got=$(paste -sd' ' "$H/order")
  if [[ $got == "$want" ]] && grep -qF -- "$text" "$H/pi-infer/logs/m9-chain.log"; then
    echo "ok   $name"
  else
    echo "FAIL $name: ran [$got], want [$want]; log:"; sed 's/^/     /' "$H/pi-infer/logs/m9-chain.log"
  fi
}

all="pilot-v3 results-v3a results-v3a results-v3b results-v3b extras:prof extras:load"
mkdir -p "$T/held" "$T/out"
echo "project-b now test" >"$T/held/pi-lock"
# Each scenario has its own HOME, so they run at the same time.
n=0
go() { n=$((n + 1)); scenario "$@" >"$T/out/$n" & }
go clean 0x0 400 "$all" "chain end"
go with-d2048 0x0 400 "pilot-v3 results-v3a results-v3a results-v3b results-v3b extras:prof extras:load pilot-v3-d2048" "postpones blocks C and D only" STAGES="d2048 extras b a pilot"
go sticky 0xe0000 400 "" "GIVE UP: throttled=0xe0000"
go wrong-governor 0x0 400 "" "GIVE UP: governor performance, want ondemand" GOVERNOR=performance
go hot-pilot 0x0 400 "pilot-v3 extras:prof extras:load pilot-v3-d2048" "blocks A and B are not started" STAGES="pilot a b extras d2048" PILOT_REASON=temp_max:75.2
go throttled-pilot 0x0 400 "pilot-v3" "STOP: throttled=0xe0000 before pilot-v3-d2048" STAGES="pilot a b extras d2048" PILOT_REASON=sticky_new:0xe0000 PILOT_STICKY=1
go busy-pilot 0x0 400 "$all" "chain end" PILOT_REASON=busy_cpus:0.7
go too-many-invalid 0x0 400 "pilot-v3 results-v3a" "more than 10 %" BAD_RESULTS=1
go late-start 0x0 200 "pilot-v3 results-v3b results-v3b extras:prof extras:load" "SKIP results-v3a"
go b-just-fits 0x0 128 "results-v3b results-v3b" "chain end" STAGES="a b" PILOT_DONE=18
go no-time-for-b 0x0 100 "pilot-v3 extras:prof extras:load" "SKIP results-v3b"
go short-slot 0x0 24 "pilot-v3" "SKIP extras load"
go night-b 0x0 170 "results-v3b results-v3b" "chain end" STAGES=b PILOT_DONE=18
go resume-b 0x0 60 "results-v3b results-v3b" "chain end" STAGES=b BEGUN=results-v3b PILOT_DONE=18
go failed 0x0 400 "pilot-v3 results-v3a" "STOP: results-v3a failed" FAIL_A=1
go killed 0x0 400 "pilot-v3 results-v3a" "ended by a signal" SIGNAL=1
go throttled-midway 0x0 400 "pilot-v3 results-v3a" "STOP: throttled=0xe0000 before results-v3a" STICKY=1
go extras-killed 0x0 400 "extras:prof" "extras prof was ended by a signal" STAGES="extras d2048" EXTRAS_RC=143
# Refused at once, with the start still an hour away (START).
go second-pilot 0x0 400 "" "pilot-v3 is already complete" PILOT_DONE=18 START=3600
go b-after-hot-pilot 0x0 400 "" "pilot-v3 has 1 runs with a heat" STAGES=b PILOT_DONE=18 PILOT_WAS=temp_max:75.2 START=3600
go b-without-pilot 0x0 400 "" "0 of 18 valid runs" STAGES=b START=3600
go pilot-cut-short 0x0 400 "$all" "chain end" PILOT_DONE=5
go out-of-time 0x0 60 "results-v3a extras:prof extras:load" "chain end" STAGES="a extras" BEGUN=results-v3a NO_TIME=1 PILOT_DONE=18
# Blocks C and D: only after their own clean pilot, and only if the slot holds them.
go deep-d 0x0 350 "results-v3d-d2048 results-v3d-d2048" "chain end" STAGES=d DEEP_DONE=18
go deep-both 0x0 1000 "results-v3d-d2048 results-v3d-d2048 results-v3c-d2048 results-v3c-d2048" "chain end" STAGES="c d" DEEP_DONE=18
go deep-c-short-slot 0x0 480 "" "SKIP results-v3c-d2048: " STAGES=c DEEP_DONE=18
go deep-c-need-set 0x0 480 "results-v3c-d2048 results-v3c-d2048" "chain end" STAGES=c DEEP_DONE=18 NEED_C=470
go deep-without-pilot 0x0 1000 "" "pilot-v3-d2048 has 0 of 18 valid runs" STAGES=d PILOT_DONE=18 START=3600
go deep-pilot-cut-short 0x0 1000 "" "pilot-v3-d2048 has 5 of 18 valid runs" STAGES=c DEEP_DONE=5 START=3600
go deep-hot-pilot 0x0 1000 "" "pilot-v3-d2048 has 1 runs with a heat" STAGES="c d" DEEP_DONE=18 DEEP_WAS=temp_max:75.2 START=3600
# After a pilot that failed on heat alone: T = 1-2 only, and every queued block must say so.
go deep-hot-two-threads 0x0 1000 "results-v3d-d2048 results-v3d-d2048 results-v3c-d2048 results-v3c-d2048" "reason: T = 1-2 only" STAGES="c d" DEEP_DONE=10 DEEP_WAS=temp_max:75.2 DEEP_WAS=start_temp:55.4 SPEC="c:[1, 2]" SPEC="d:[1, 2]"
go deep-hot-one-block 0x0 350 "results-v3d-d2048 results-v3d-d2048" "chain end" STAGES=d DEEP_DONE=18 DEEP_WAS=temp_max:75.2 SPEC="c:[1, 2, 3]" SPEC="d:[1, 2]"
go deep-hot-one-of-two 0x0 1000 "" "may run with T = 1-2 only" STAGES="c d" DEEP_DONE=18 DEEP_WAS=temp_max:75.2 SPEC="c:[1, 2, 3]" SPEC="d:[1, 2]" START=3600
go deep-clock-two-threads 0x0 1000 "" "1 runs with a throttle or clock reason" STAGES=d DEEP_DONE=18 DEEP_WAS=clock_dip:2.1 SPEC="d:[1, 2]" START=3600
go deep-hot-and-throttled 0x0 1000 "" "1 runs with a throttle or clock reason" STAGES=d DEEP_DONE=17 DEEP_WAS=temp_max:75.2 DEEP_WAS=sticky_new:0x80000 SPEC="d:[1, 2]" START=3600
go deep-two-threads-no-pilot 0x0 1000 "" "0 of 18 valid runs" STAGES=d SPEC="d:[1, 2]" START=3600
# The extra test E: after a complete C, from this chain or an earlier one, and never past a hot pilot.
go extra-after-c 0x0 700 "results-v3c-d2048 results-v3c-d2048 results-v3e-fa-d2048 results-v3e-fa-d2048" "chain end" STAGES="c e" DEEP_DONE=18 RUNS_C=10
go extra-order 0x0 700 "results-v3c-d2048 results-v3c-d2048 results-v3e-fa-d2048 results-v3e-fa-d2048" "chain end" STAGES="e c" DEEP_DONE=18 RUNS_C=10
go extra-c-unfinished 0x0 700 "results-v3c-d2048 results-v3c-d2048" "SKIP results-v3e-fa-d2048: block C has 10 of 180 valid runs" STAGES="c e" DEEP_DONE=18
go extra-c-out-of-time 0x0 700 "results-v3c-d2048" "SKIP results-v3e-fa-d2048: block C has 5 of 180 valid runs" STAGES="c e" DEEP_DONE=18 NO_TIME=1
go extra-c-invalid 0x0 700 "results-v3c-d2048" "STOP: more than 10 % of the attempts are invalid" STAGES="c e" DEEP_DONE=18 BAD_RESULTS=1 RUNS_C=5
go extra-alone 0x0 400 "" "block C has 0 of 180 valid runs" STAGES=e DEEP_DONE=18
go extra-short-slot 0x0 100 "" "SKIP results-v3e-fa-d2048: " STAGES=e DEEP_DONE=18 RUNS_C=0
go extra-sticky-bit 0x0 700 "results-v3c-d2048" "STOP: throttled=0xe0000 before results-v3c-d2048" STAGES="c e" DEEP_DONE=18 RUNS_C=10 STICKY=1
go extra-hot-pilot 0x0 700 "" "may run with T = 1-2 only" STAGES="c e" DEEP_DONE=18 DEEP_WAS=temp_max:75.2 SPEC="c:[1, 2]" START=3600
go extra-without-pilot 0x0 700 "" "pilot-v3-d2048 has 0 of 18 valid runs" STAGES=e START=3600
# The extra tests F and G: in this order, without a pilot, each only if the slot holds it.
go short-both 0x0 400 "results-v3f-fa-tg128 results-v3f-fa-tg128 results-v3g-fa-pp512 results-v3g-fa-pp512" "chain end" STAGES="g f"
go short-second-too-late 0x0 400 "results-v3f-fa-tg128 results-v3f-fa-tg128" "SKIP results-v3g-fa-pp512: " STAGES="f g" NEED_G=500
go short-slot-too-short 0x0 60 "" "SKIP results-v3f-fa-tg128: " STAGES="f g"
go short-unchecked 0x0 400 "" "no passed output check" STAGES="f g" UNCHECKED=1 START=3600
go deep-same-chain 0x0 1000 "" "pilot-v3-d2048 has 0 of 18 valid runs" STAGES="d2048 d" START=3600
go second-deep-pilot 0x0 400 "" "pilot-v3-d2048 is already complete" STAGES=d2048 DEEP_DONE=18 START=3600
# The runner plans to be done 4 min before it is killed (WANT_STOP_BY).
go late-finish 0x0 0 "pilot-v3" "chain end" STAGES=pilot SECS=248 LATE=1
go killed-at-stop 0x0 0 "pilot-v3" "rc=124" STAGES=pilot SECS=30 HANG=1
if command -v flock >/dev/null; then
  go second-chain 0x0 400 "" "GIVE UP: another chain" FIRST=alive
  go orphan-start-sleep 0x0 400 "results-v3b results-v3b" "chain end" STAGES=b FIRST=start-killed PILOT_DONE=18
  go orphan-lock-sleep 0x0 400 "results-v3b results-v3b" "chain end" STAGES=b FIRST=lock-killed PILOT_DONE=18
else
  echo "no flock here: the three one-chain scenarios are left out"
fi
go check-first 0x0 400 "extras:tests same pilot-v3 results-v3b results-v3b" "check rc=0" STAGES="check pilot b" UNCHECKED=1
go check-different 0x0 400 "extras:tests same" "STOP: the check did not pass" STAGES="check pilot a b" UNCHECKED=1 CHECK_BAD=1
go check-unit-test-fails 0x0 400 "extras:tests same" "STOP: the check did not pass" STAGES="check pilot" UNCHECKED=1 UNIT=FAILED
go check-no-verdict 0x0 400 "extras:tests same" "STOP: the check did not pass" STAGES="check pilot" UNCHECKED=1 CHECK_SILENT=1
go unchecked 0x0 400 "" "has no passed output check" UNCHECKED=1 START=3600
go checked-other-binary 0x0 400 "" "has no passed output check" STAGES=d2048 OTHER_BINARY=1 START=3600
go swapped-while-waiting 0x0 400 "" "no longer the one that passed" START=25 SWAP=1
go held 0x0 400 "" "GIVE UP: the lock is still held"
wait
cat "$T"/out/*
(($(grep -c '^ok ' <(cat "$T"/out/*)) == n)) || { echo "FAILED"; exit 1; }
