#!/usr/bin/env bash
# Laptop test of pi/v4-chain.sh (fake Pi: runner, checks, vcgencmd, sudo, uname), pi/v4-queue.sh and
# pi/v4-deploy.sh (throwaway repository; fake cargo, ssh, scp). Needs bash, coreutils and git only; about
# a minute.   bash pi/v4-chain-test.sh        ONLY=<regex> picks chain scenarios by name
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/out"

# scenario <name> <minutes to stop-by> <expected order of stages> <expected log text> <stages> [setting...]
# Settings: PILOT=<valid runs>, DAY1=<valid runs>, DAY2=<valid runs>, AGO1=, AGO2=<hours since their runs>,
# CAMPAIGN=v4g (default v4p), PILOT_WAS=<a reason on record>, UNCHECKED=1, V3=<the old binary's content>, THR=<word>, HELD=1; the rest is for the fakes.
scenario() {
  local name=$1 mins=$2 want=$3 text=$4 stages=$5
  shift 5
  local H=$T/$name P=$T/$name/pi-infer v s ms up got start=0
  local PILOT= DAY1= DAY2= AGO1=13 AGO2=1 PILOT_WAS= UNCHECKED= V3=old THR=0x0 HELD= START= REAL= CAMPAIGN=v4p HERE=m9v4 log=v4-chain.log specs refs=()
  for v in "$@"; do case ${v%%=*} in PILOT | DAY1 | DAY2 | AGO1 | AGO2 | PILOT_WAS | UNCHECKED | V3 | THR | HELD | START | REAL | CAMPAIGN) printf -v "${v%%=*}" %s "${v#*=}" ;; esac; done
  specs=(pilot-v4p results-v4p-day1 results-v4p-day2)
  [[ $CAMPAIGN == v4g ]] && HERE=v4g log=v4g-chain.log specs=(pilot-v4g results-v4g-day{1,2}-{tg128,d2048})
  for v in "${specs[@]}"; do refs+=("$v:g-$v:b-$v"); done
  mkdir -p "$H/bin" "$P/"{bin,m9v3,m9v4,v4g,logs,runs,campaigns}
  cp "$here/v4-chain.sh" "$P/$HERE/"
  cp "$here/pi-lock" "$P/bin/"
  echo "$V3" >"$P/m9v3/pinfer-musl"; echo a2f0660 >"$P/m9v3/COMMIT"; sha256sum <"$P/m9v3/pinfer-musl" | cut -c1-64 >"$P/m9v3/SAME"
  echo new >"$P/m9v4/pinfer-musl"; echo 0123 >"$P/m9v4/COMMIT"
  [[ $UNCHECKED && $CAMPAIGN == v4p ]] || sha256sum <"$P/m9v4/pinfer-musl" | cut -c1-64 >"$P/m9v4/SAME"
  [[ $UNCHECKED ]] || cp "$P/m9v4/SAME" "$P/v4g/SAME-FUSED"
  touch "$H/fan"
  echo ondemand >"$H/gov"
  [[ $HELD ]] && echo "project-b now test" >"$H/pi-lock"
  printf '#!/bin/sh\n[ -e "$HOME/hot" ] && echo throttled=0xe0000 || echo throttled=%s\n' "$THR" >"$H/bin/vcgencmd"
  printf '#!/bin/sh\necho benchmode: off\n' >"$H/bin/sudo"
  printf '#!/bin/sh\necho 6.12.105-lab+\n' >"$H/bin/uname"
  # The fake checks: SAME_FAILS, TESTS_FAIL, NOISY=<polls that aren't quiet>, NO_LOG.
  cat >"$P/$HERE/v4-check.sh" <<'C'
#!/usr/bin/env bash
cd "$HOME/pi-infer/m9v4"
case $1 in
tests) echo tests >>"$HOME/order"; [[ -z ${TESTS_FAIL:-} ]] || exit 3; echo "6 test runs passed" ;;
same) echo same >>"$HOME/order"; [[ -z ${SAME_FAILS:-} ]] || { echo "only 15 of 16 identical"; exit 3; }; sha256sum <pinfer-musl | cut -c1-64 >SAME; echo "16 of 16 identical" ;;
fused) echo fused >>"$HOME/order"; [[ -z ${FUSED_FAILS:-} ]] || { echo "result: 19 of 20 identical"; exit 1; }; cp SAME ../v4g/SAME-FUSED ;;
quiet)
  [[ -n ${NO_LOG:-} ]] && { echo "the kernel log can't be read" >&2; exit 2; }
  echo x >>"$HOME/polls"
  (($(wc -l <"$HOME/polls") > ${NOISY:-0})) || { echo "NOT QUIET: 290 kernel lines"; exit 1; }
  echo "quiet: 0 kernel lines in the last 300 s" ;;
count) [[ $2 =~ ^[0-9]+$ ]] && echo "kernel lines: 7 in 60 s" ;;
esac
C
  if [[ $REAL ]]; then # the real checks, with a fake kernel log
    cp "$here/v4-check.sh" "$P/$HERE/"
    printf '#!/bin/sh\necho "[    0.000000] pi kernel: boot"\n' >"$H/bin/journalctl"
  fi
  # The fake runner. The specs must come with their own commit and checksum.
  cat >"$P/m9v4/pinfer-lab" <<'R'
#!/usr/bin/env bash
n=$(basename "$3" .toml)
echo "$n" >>"$HOME/order"
[[ " $* " == *" --stop-by $WANT_STOP_BY "* && " $* " == *" --spec-git g-$n --spec-blob-sha256 b-$n "* ]] || { echo "bad arguments: $*"; exit 1; }
d=$HOME/pi-infer/runs/$n; mkdir -p "$d"
rec() { for _ in $(seq "$3"); do echo "{\"start\":{\"laptop_utc_ms_est\":$(date +%s)000},\"verdict\":{\"flags\":[],\"reasons\":[$1],\"valid\":$2},\"warmup\":false}"; done >>"$d/runs.jsonl"; }
k=$(grep -c "^$n$" "$HOME/order")
[[ -n ${FAILS:-} ]] && { echo "$n s01: error (disk full); this session 3 valid / 0 invalid; campaign 3/160 valid"; exit 1; }
[[ -n ${SIGNAL:-} ]] && { echo "$n s01: ended (signal); this session 9 valid / 0 invalid; campaign 9/160 valid"; exit 0; }
[[ -n ${STICKY:-} ]] && touch "$HOME/hot"
case $n in
pilot-*)
  [[ -n ${REASON:-} ]] && rec "\"$REASON\"" false 1
  rec "" true "${SHORT:-24}"
  echo "$n s01: ended (complete); this session 24 valid / 0 invalid; campaign 24/24 valid, complete" ;;
*)
  [[ -n ${BAD:-} ]] && rec '"busy_cpus:0.9"' false 20
  [[ -n ${STUCK:-} ]] && { echo "$n s01: ended (block_cap); this session 0 valid / 0 invalid; campaign 0/160 valid"; exit 0; }
  [[ -n ${NO_TIME:-} ]] && { echo "$n s01: ended (stop_by); this session 90 valid / 0 invalid; campaign 90/160 valid"; exit 0; }
  if [[ $n == *-tg128 && -z ${TWICE:-} ]]; then rec "" true 160; echo "$n s01: ended (complete); this session 160 valid / 0 invalid; campaign 160/160 valid, complete"
  elif [[ -n ${TWICE:-} ]] && ((k == 1)); then rec "" true 80; echo "$n s01: ended (block_cap); this session 80 valid / 0 invalid; campaign 80/160 valid"
  else rec "" true 80; echo "$n s02: ended (complete); this session 80 valid / 0 invalid; campaign 160/160 valid, complete"; fi ;;
esac
R
  chmod +x "$H"/bin/* "$P/bin"/* "$P/m9v4"/* "$P/$HERE"/*
  : >"$H/order"
  s=$(date +%s)
  begun() { # <campaign> <valid runs> <hours ago>
    mkdir -p "$P/runs/$1"
    for _ in $(seq "$2"); do echo "{\"start\":{\"laptop_utc_ms_est\":$((s - $3 * 3600))000},\"verdict\":{\"reasons\":[],\"valid\":true},\"warmup\":false}"; done >"$P/runs/$1/runs.jsonl"
  }
  [[ $PILOT ]] && begun "pilot-$CAMPAIGN" "$PILOT" 14
  [[ $PILOT_WAS ]] && echo "{\"verdict\":{\"reasons\":[\"$PILOT_WAS\"],\"valid\":false},\"warmup\":false}" >>"$P/runs/pilot-$CAMPAIGN/runs.jsonl"
  if [[ $CAMPAIGN == v4p ]]; then
    [[ $DAY1 ]] && begun results-v4p-day1 "$DAY1" "$AGO1"
    [[ $DAY2 ]] && begun results-v4p-day2 "$DAY2" "$AGO2"
  else # <runs of -tg128>+<runs of -d2048>; the second part ran an hour after the first
    [[ $DAY1 ]] && begun results-v4g-day1-tg128 "${DAY1%+*}" "$((AGO1 + 1))" && begun results-v4g-day1-d2048 "${DAY1#*+}" "$AGO1"
  fi
  start=${START:-0}
  s=$(date +%s) ms=$(date +%s%3N)
  read -r up _ </proc/uptime
  up=$((${up%.*} * 1000 + 10#${up#*.} * 10))
  env HOME="$H" PATH="$H/bin:$PATH" FAN="$H/fan" GOV="$H/gov" LOCK_POLL_S=1 QUIET_POLL_S=0 STAGES="$stages" \
    WANT_STOP_BY="$(((s + mins * 60 - 240) * 1000))" "$@" \
    OLD_SHA=$(echo old | sha256sum | cut -c1-64) timeout 60 bash "$P/$HERE/v4-chain.sh" "$((s + start))" "$((s + start + 2))" "$((s + mins * 60))" "$ms" "$up" \
    "${refs[@]}" || true
  got=$(paste -sd' ' "$H/order")
  if [[ $got == "$want" ]] && grep -qF -- "$text" "$P/logs/$log"; then echo "ok   $name"; else
    echo "FAIL $name: ran [$got], want [$want] and \"$text\"; log:"; sed 's/^/     /' "$P/logs/$log"
  fi
}
n=0
# Each scenario has its own HOME; six run at a time.
go() {
  [[ $1 =~ ${ONLY:-.} ]] || return 0
  n=$((n + 1))
  while (($(jobs -rp | wc -l) >= 6)); do sleep 0.05; done
  scenario "$@" >"$T/out/$(printf %02d $n)" 2>&1 &
}
D1=results-v4p-day1 D2=results-v4p-day2
go first-day 200 "tests same pilot-v4p $D1" "chain end" "day1 check pilot" UNCHECKED=1
go kernel-lines 200 "$D1" "$D1: kernel lines: 7 in 60 s" day1 PILOT=24
go real-check-script 200 "$D1" "quiet: 0 kernel lines in the last" day1 PILOT=24 REAL=1
go two-sessions 300 "$D1 $D1" "chain end" day1 PILOT=24 TWICE=1
go second-day 200 "$D2" "chain end" day2 PILOT=24 DAY1=160
go second-day-too-soon 200 "" "day 2 can start at" day2 PILOT=24 DAY1=160 AGO1=11
go second-day-booked-later 900 "" "chain start" day2 PILOT=24 DAY1=159 START=7200
go both-days 900 "" "can't share a chain" "day1 day2" PILOT=24
go day2-without-day1 200 "" "day 1 has 0 of 160" day2 PILOT=24
go day1-again 200 "" "already complete" day1 PILOT=24 DAY1=160
go day1-resumed 60 "$D1" "chain end" day1 PILOT=24 DAY1=80 AGO1=2
go day1-stale 200 "" "no longer be one day" day1 PILOT=24 DAY1=80 AGO1=13
go no-pilot 200 "" "0 of 24 valid runs" day1
go hot-pilot-before 200 "" "the user's decision" day1 PILOT=24 PILOT_WAS=temp_max:75.2
go hot-pilot 200 "pilot-v4p" "pilot not clean (1 runs" "pilot day1" REASON=temp_max:75.2
go short-pilot 200 "pilot-v4p" "20 of 24 valid" "pilot day1" SHORT=20
go pilot-again 200 "" "pilot-v4p is already complete" pilot PILOT=24
go unchecked 200 "" "no passed output check" "pilot day1" UNCHECKED=1
go same-fails 200 "tests same" "check same rc=3" "check pilot day1" UNCHECKED=1 SAME_FAILS=1
go tests-fail 200 "tests" "check tests rc=3" "check pilot" UNCHECKED=1 TESTS_FAIL=1
go other-v3-binary 200 "" "campaign v3's checked binary" "check pilot" V3=changed
go noisy-then-quiet 200 "$D1" "chain end" day1 PILOT=24 NOISY=3
go noisy 200 "" "NOT QUIET: 290 kernel lines; the day was not started" day1 PILOT=24 NOISY=99 QUIET_TRIES=4
go unreadable-log 200 "" "can't be read; the day was not started" day1 PILOT=24 NO_LOG=1
go throttled 200 "" "GIVE UP: throttled=0xe0000" "check pilot" THR=0xe0000
go throttled-midway 200 "pilot-v4p" "STOP: throttled=0xe0000 before $D1" "pilot day1" STICKY=1
go too-short 60 "pilot-v4p" "SKIP $D1" "pilot day1"
go too-many-invalid 200 "$D1" "more than 10 %" day1 PILOT=24 BAD=1 TWICE=1
go failed 200 "$D1" "STOP: $D1 failed" day1 PILOT=24 FAILS=1
go killed 200 "$D1" "ended by a signal" day1 PILOT=24 SIGNAL=1
go no-progress 300 "$D1" "added no valid run" day1 PILOT=24 STUCK=1
go out-of-time 200 "$D1" "chain end" day1 PILOT=24 NO_TIME=1
go lock-held 200 "" "the lock is still held" day1 PILOT=24 HELD=1
# Campaign v4g: other files, a check of its own, days in two parts.
S1=results-v4g-day1-tg128 L1=results-v4g-day1-d2048 S2=results-v4g-day2-tg128 L2=results-v4g-day2-d2048 G=CAMPAIGN=v4g
go g-first-day 400 "fused pilot-v4g $S1 $L1" "chain end" "check pilot day1" $G UNCHECKED=1 SHORT=12
go g-unchecked 400 "" "no passed output check" "pilot day1" $G UNCHECKED=1
go g-fused-fails 400 "fused" "check fused rc=1" "check pilot day1" $G UNCHECKED=1 FUSED_FAILS=1
go g-hot-pilot 400 "pilot-v4g" "pilot not clean (1 runs" "pilot day1" $G SHORT=12 REASON=temp_max:75.4
go g-short-pilot 400 "pilot-v4g" "11 of 12 valid" "pilot day1" $G SHORT=11
go g-no-time-for-a-day 300 "" "SKIP $S1: " day1 $G PILOT=12
go g-second-part-only 60 "$L1" "chain end" day1 $G PILOT=12 DAY1=160+30 AGO1=2
go g-both-parts-resumed 60 "$S1 $L1" "chain end" day1 $G PILOT=12 DAY1=100+0 AGO1=2
go g-first-part-cut-off 400 "$S1" "chain end" day1 $G PILOT=12 NO_TIME=1 TWICE=1
go g-day1-complete 400 "" "results-v4g-day1 is already complete" day1 $G PILOT=12 DAY1=160+80
go g-day1-stale 400 "" "no longer be one day" day1 $G PILOT=12 DAY1=160+40 AGO1=11
go g-second-day 400 "$S2 $L2" "chain end" day2 $G PILOT=12 DAY1=160+80 AGO1=12
go g-second-day-too-soon 400 "" "day 2 can start at" day2 $G PILOT=12 DAY1=160+80 AGO1=11
go g-second-day-without-long-prompts 400 "" "day 1 has 239 of 240" day2 $G PILOT=12 DAY1=160+79
go g-extra-short-runs-dont-count-as-long 400 "" "day 1 has 170 of 240" day2 $G PILOT=12 DAY1=200+10
wait
cat "$T"/out/* 2>/dev/null || true

# Queue and deploy: a throwaway repository whose main holds the scripts.
R=$T/repo F=$T/fake
mkdir -p "$R/pi" "$R/campaigns" "$F" "$T/pi-home/pi-infer/"{bin,m9v4}
cp "$here"/v4-*.sh "$here"/{v4g-push,m9-fused-check,pinfer-bench}.sh "$R/pi/"
echo '{"prompts": []}' >"$R/campaigns/prompts-v4p.json"
for s in pilot-v4p $D1 pilot-v4g $S1 $L1; do printf '# FROZEN\nname = "%s"\n' $s >"$R/campaigns/$s.toml"; done
printf '# DRAFT\n' >"$R/campaigns/$D2.toml"
echo target >"$R/.gitignore"
g() { git -C "$R" -c user.name=t -c user.email=t@example.invalid -c core.autocrlf=false "$@"; }
g init -q
g add . && g commit -qm one
g update-ref refs/remotes/origin/main HEAD
one=$(g rev-parse HEAD)
ok=0 all=0
is() { # <what> <expected exit code> <expected text> <command...>
  local what=$1 code=$2 text=$3 rc=0 out
  shift 3
  out=$(cd "$R" && PATH="$F:$PATH" FAKE_HOME="$T/pi-home" FUSED="${FUSED:-$one}" "$@" 2>&1) || rc=$?
  all=$((all + 1))
  if ((rc == code)) && [[ $out == *"$text"* ]]; then ok=$((ok + 1)); echo "ok   $what"; else echo "FAIL $what: exit $rc, want $code with \"$text\"; got: $out"; fi
}
when=("$(date -d '+1 hour' '+%F %T')" "$(date -d '+2 hours' '+%F %T')" "$(date -d '+5 hours' '+%F %T')")
blob=$(g show "HEAD:campaigns/$D1.toml" | sha256sum | cut -c1-64)
is "queue names the frozen spec, its commit and checksum" 0 "$D1:$one:$blob" env DRY_RUN=1 STAGES="check pilot day1" bash pi/v4-queue.sh "${when[@]}"
is "queue refuses a draft" 1 "still a draft" env DRY_RUN=1 STAGES=day2 bash pi/v4-queue.sh "${when[@]}"
is "queue names both parts of a v4g day" 0 "$S1:$one:$(g show "HEAD:campaigns/$S1.toml" | sha256sum | cut -c1-64) $L1:$one:" env DRY_RUN=1 CAMPAIGN=v4g STAGES="check pilot day1" bash pi/v4-queue.sh "${when[@]}"
is "and calls the chain in v4g's folder" 0 "CAMPAIGN=v4g STAGES='pilot' v4g/v4-chain.sh" env DRY_RUN=1 CAMPAIGN=v4g STAGES=pilot bash pi/v4-queue.sh "${when[@]}"
is "queue refuses an unknown campaign" 2 "unknown campaign: v5" env DRY_RUN=1 CAMPAIGN=v5 STAGES=pilot bash pi/v4-queue.sh "${when[@]}"
is "queue refuses an unknown stage" 2 "unknown stage: day3" env DRY_RUN=1 STAGES=day3 bash pi/v4-queue.sh "${when[@]}"
is "queue wants the stages named" 2 "STAGES=" env DRY_RUN=1 bash pi/v4-queue.sh "${when[@]}"
is "queue refuses a start in the past" 1 "in the past" env DRY_RUN=1 STAGES=day1 bash pi/v4-queue.sh "2026-01-01" "${when[@]:1}"
# The fake cargo builds small files; ssh runs its command in the fake Pi's home; scp copies into it.
cat >"$F/cargo" <<'X'
#!/usr/bin/env bash
[[ -z ${NO_CARGO:-} ]] || { echo "cargo was called"; exit 9; }
r=target/aarch64-unknown-linux-musl/release; mkdir -p $r
if [[ $1 == build ]]; then echo engine >$r/pinfer; echo lab >$r/pinfer-lab; else echo unit >$r/unit; echo "{\"executable\":\"$r/unit\"}"; fi
X
printf '#!/usr/bin/env bash\nHOME=$FAKE_HOME exec bash -c "${@: -1}"\n' >"$F/ssh"
cat >"$F/scp" <<'X'
#!/usr/bin/env bash
while [[ $1 == -* ]]; do [[ $1 == -o ]] && shift; shift; done
for f in "${@:1:$#-1}"; do cp "$f" "$FAKE_HOME/pi-infer/m9v4/"; done
[[ -z ${DAMAGE:-} ]] || echo x >>"$FAKE_HOME/pi-infer/m9v4/pinfer-musl"
X
printf '#!/bin/sh\nexit ${CHAIN_WAITS:-0}\n' >"$F/flock"
chmod +x "$F"/*
cp "$here/pi-lock" "$T/pi-home/pi-infer/bin/" && chmod +x "$T/pi-home/pi-infer/bin/pi-lock"
is "deploy stages a build of main" 0 "nothing copied" env STAGE_ONLY=1 bash pi/v4-deploy.sh
is "deploy wants the laptop's checksums" 1 "checksums of the staged commit" env PUSH_ONLY=1 bash pi/v4-deploy.sh
echo "commit 0000" >"$R/target/v4-refs.txt"
is "deploy refuses another commit's checksums" 1 "checksums of the staged commit" env PUSH_ONLY=1 bash pi/v4-deploy.sh
echo "commit $one" >"$R/target/v4-refs.txt"
is "deploy refuses checksums of other prompts" 1 "made with other prompts" env PUSH_ONLY=1 bash pi/v4-deploy.sh
echo "prompts $(sha256sum <"$R/campaigns/prompts-v4p.json" | cut -c1-64)" >>"$R/target/v4-refs.txt"
is "deploy copies nothing while a chain waits" 1 "nothing was copied" env PUSH_ONLY=1 CHAIN_WAITS=1 bash pi/v4-deploy.sh
is "and has freed the lock" 1 "" test -e "$T/pi-home/pi-lock"
echo "project-b now test" >"$T/pi-home/pi-lock"
is "deploy copies nothing under another project's lock" 1 "nothing was copied" env PUSH_ONLY=1 bash pi/v4-deploy.sh
is "and leaves that lock alone" 0 "project-b now test" cat "$T/pi-home/pi-lock"
rm -f "$T/pi-home/pi-lock"
is "deploy notices a damaged copy" 1 "differs from the staged file" env PUSH_ONLY=1 DAMAGE=1 bash pi/v4-deploy.sh
is "deploy copies and compares, without building" 0 "copied and compared 11 files" env PUSH_ONLY=1 NO_CARGO=1 bash pi/v4-deploy.sh
is "the lock is free again" 1 "" test -e "$T/pi-home/pi-lock"
# v4g-push.sh takes v4p's record of the two builds from the repository and compares the Pi's files with it.
mkdir -p "$R/docs" "$R/data/raw/$D1" "$T/pi-home/pi-infer/m9v3"
echo "a long text" >"$R/docs/writeup-1.md"; echo '{}' >"$R/campaigns/prompts-v4g.json"
for d in m9v3 m9v4; do for f in pinfer-musl pinfer-musl-bench; do echo "$d $f" >"$T/pi-home/pi-infer/$d/$f"; done; done
sha() { sha256sum <"$T/pi-home/pi-infer/$1" | cut -c1-64; }
{ echo '{ "engine_files": {'; for v in 3 4; do printf '  "pinfer-v%s": {\n    "pinfer-musl": "%s",\n    "pinfer-musl-bench": "%s"\n  },\n' $v "$(sha m9v$v/pinfer-musl)" "$(sha m9v$v/pinfer-musl-bench)"; done; echo '  "x": {} } }'; } >"$R/data/raw/$D1/manifest.json"
is "push wants its files committed" 128 "" bash pi/v4g-push.sh
g add . && g commit -qm push
is "push copies the scripts of v4g" 0 "copied and compared 6 files" bash pi/v4g-push.sh
is "with the chain and the long text" 0 "" bash -c "cmp '$R/pi/v4-chain.sh' '$T/pi-home/pi-infer/v4g/v4-chain.sh' && cmp '$R/docs/writeup-1.md' '$T/pi-home/pi-infer/v4g/long.txt'"
is "push copies nothing while a chain waits" 1 "nothing was copied" env CHAIN_WAITS=1 bash pi/v4g-push.sh
echo other >"$T/pi-home/pi-infer/m9v4/pinfer-musl"
is "push refuses a build that v4p didn't measure" 1 "isn't the one campaign v4p measured" bash pi/v4g-push.sh
is "the lock is free after all of them" 1 "" test -e "$T/pi-home/pi-lock"
g update-ref refs/remotes/origin/main HEAD
one=$(g rev-parse HEAD)
echo "# x" >>"$R/pi/v4-check.sh"
is "deploy refuses a changed tree" 1 "not clean" env STAGE_ONLY=1 bash pi/v4-deploy.sh
g commit -qam two
is "deploy refuses a commit that isn't on main" 1 "not on origin/main" env STAGE_ONLY=1 bash pi/v4-deploy.sh
# The engine from a checkout of main, the scripts from a branch ahead of it.
g worktree add -q --detach "$R/target/src" "$one"
is "deploy builds main from a second checkout" 0 "(commit $one)" env SRC=target/src STAGE_ONLY=1 bash pi/v4-deploy.sh
is "with the scripts of this branch" 0 "" cmp "$R/pi/v4-check.sh" "$R/target/pi/m9v4/v4-check.sh"
echo "# y" >>"$R/target/src/pi/v4-check.sh"
is "deploy refuses a changed second checkout" 1 "target/src is not clean" env SRC=target/src STAGE_ONLY=1 bash pi/v4-deploy.sh
g update-ref refs/remotes/origin/main HEAD
two=$(g rev-parse HEAD)
g checkout -q "$one"
FUSED=$two is "deploy wants fused multiply-add in the engine" 1 "doesn't contain fused" env STAGE_ONLY=1 bash pi/v4-deploy.sh

good=$(cat "$T"/out/* 2>/dev/null | grep -c '^ok ' || true)
echo "chain: $good of $n ok; queue and deploy: $ok of $all ok"
((good == n && ok == all))
