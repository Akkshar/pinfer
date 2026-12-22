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
  mkdir -p "$H/bin" "$H/pi-infer/"{bin,m9,logs,runs,campaigns}
  cp "$here/m9-chain.sh" "$here/pi-lock" "$H/pi-infer/m9/"
  cp "$here/pi-lock" "$H/pi-infer/bin/"
  echo deadbeef >"$H/pi-infer/m9/COMMIT"
  touch "$H/fan"
  printf '#!/bin/sh\necho throttled=%s\n' "$thr" >"$H/bin/vcgencmd"
  printf '#!/bin/sh\necho benchmode: off\n' >"$H/bin/sudo"
  printf '#!/bin/sh\necho 6.12.105-lab+\n' >"$H/bin/uname"
  printf '#!/bin/sh\necho "extras:$STAGES" >>"$HOME/order"\n' >"$H/pi-infer/m9/m9-extras.sh"
  # The fake runner: results-v1 completes in its second session unless told otherwise.
  cat >"$H/pi-infer/m9/pinfer-lab" <<'R'
#!/usr/bin/env bash
n=$(basename "$3" .toml)
echo "$n" >>"$HOME/order"
[[ " $* " == *" --stop-by "* && " $* " == *" --spec-git g-$n "* ]] || { echo "bad arguments: $*"; exit 1; }
d=$HOME/pi-infer/runs/$n; mkdir -p "$d"
rec() { echo "{\"verdict\":{\"flags\":[],\"reasons\":[$1],\"valid\":$2},\"warmup\":false}" >>"$d/runs.jsonl"; }
k=$(grep -c "^$n$" "$HOME/order")
case $n in
  pilot-m9)
    [[ -n ${PILOT_REASON:-} ]] && rec "\"$PILOT_REASON\"" false
    rec "" true
    echo "$n s01: ended (complete); this session 12 valid / 0 invalid; campaign 12/12 valid, complete" ;;
  results-v1)
    for _ in 1 2 3 4 5; do rec "" true; done
    [[ -n ${BAD_RESULTS:-} ]] && rec '"busy_cpus:0.9"' false
    if ((k == 1)); then echo "$n s01: ended (block_cap); this session 240 valid / 0 invalid; campaign 240/480 valid"
    else echo "$n s02: ended (complete); this session 240 valid / 0 invalid; campaign 480/480 valid, complete"; fi ;;
  *) echo "$n s01: ended (complete); this session 12 valid / 0 invalid; campaign 12/12 valid, complete" ;;
esac
R
  chmod +x "$H"/bin/* "$H"/pi-infer/{bin,m9}/*
  : >"$H/order"
  local s ms
  s=$(date +%s) ms=$(date +%s%3N)
  env HOME="$H" PATH="$H/bin:$PATH" FAN="$H/fan" LOCK_POLL_S=1 "$@" bash "$H/pi-infer/m9/m9-chain.sh" \
    "$s" "$((s + 2))" "$((s + mins * 60))" "$ms" "$ms" \
    pilot-m9:g-pilot-m9:b results-v1:g-results-v1:b pilot-m9-d2048:g-pilot-m9-d2048:b || true
  local got
  got=$(paste -sd' ' "$H/order")
  if [[ $got == "$want" ]] && grep -qF -- "$text" "$H/pi-infer/logs/m9-chain.log"; then
    echo "ok   $name"
  else
    echo "FAIL $name: ran [$got], want [$want]; log:"; sed 's/^/     /' "$H/pi-infer/logs/m9-chain.log"
  fi
}

all="pilot-m9 results-v1 results-v1 pilot-m9-d2048 extras:prof extras:load"
mkdir -p "$T/held" "$T/out"
echo "project-b now test" >"$T/held/pi-lock"
# Each scenario has its own HOME, so they run at the same time.
scenario clean 0x0 400 "$all" "chain end" >"$T/out/1" &
scenario sticky 0xe0000 400 "" "GIVE UP: throttled=0xe0000" >"$T/out/2" &
scenario hot-pilot 0x0 400 "pilot-m9" "results-v1 was not started" PILOT_REASON=temp_max:75.2 >"$T/out/3" &
scenario busy-pilot 0x0 400 "$all" "chain end" PILOT_REASON=busy_cpus:0.7 >"$T/out/4" &
scenario too-many-invalid 0x0 400 "pilot-m9 results-v1" "more than 10 %" BAD_RESULTS=1 >"$T/out/5" &
scenario short-slot 0x0 15 "pilot-m9" "SKIP extras load" >"$T/out/6" &
scenario later-slot 0x0 400 "results-v1 results-v1" "chain end" STAGES=results >"$T/out/7" &
scenario held 0x0 400 "" "GIVE UP: the lock is still held" >"$T/out/8" &
wait
cat "$T"/out/*
(($(grep -c '^ok ' <(cat "$T"/out/*)) == 8)) || { echo "FAILED"; exit 1; }
