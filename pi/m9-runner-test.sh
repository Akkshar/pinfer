#!/usr/bin/env bash
# Test of the real campaign runner with a stand-in engine, on any Linux box (not
# the Pi): kill -9 and resume, a run cut off half way, a gate failure.
#   cargo build -p pinfer-lab && bash pi/m9-runner-test.sh [target/debug/pinfer-lab]
# Needs python3. It takes about 40 s: the gates measure for real.
set -euo pipefail
LAB=$(realpath "${1:-target/debug/pinfer-lab}")
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL $*"; exit 1; }

# setup <dir> <canary_min_ghz>: a HOME with a model, a fake llama-bench and a pilot spec.
setup() {
  local H=$T/$1
  mkdir -p "$H"
  # Larger than nothing, smaller than half of any machine's memory.
  head -c 4096 /dev/zero >"$H/model.gguf"
  cat >"$H/bench" <<'B'
#!/bin/sh
# Prints pp512, waits, prints tg128. With $HOME/cut, it dies in between once.
echo '{"n_prompt":512,"n_gen":0,"n_depth":0,"avg_ts":50.0,"stddev_ts":0.0,"samples_ts":[50.0]}'
if [ -e "$HOME/cut" ]; then rm "$HOME/cut"; exit 1; fi
sleep 1
echo '{"n_prompt":0,"n_gen":128,"n_depth":0,"avg_ts":5.0,"stddev_ts":0.0,"samples_ts":[5.0]}'
B
  chmod +x "$H/bench"
  cat >"$H/spec.toml" <<S
[campaign]
name = "t"
kind = "pilot"
description = "runner test"
n = 4
order_seed = 1
max_block_minutes = 5
run_timeout_s = 30
max_attempts = 3
session_warmups = 1

[gates]
max_temp_c = 200.0
start_temp_c = 200.0
cooldown_cap_s = 1
canary_min_ghz = $2
min_sample_clock_ghz = 0.0
max_busy_cpus = 1000.0
max_proc_pct = 100000.0
busy_window_s = 0.1
busy_wait_cap_s = 1

[matrix]
threads = [1]
tests = ["pp512", "tg128"]
cpusets = { "1" = [1] }

[[engine]]
name = "fake"
kind = "llama-bench"
bin = "~/bench"
build = "stand-in"
pinning = "omp"
args = ["-r", "1"]

[[model]]
name = "m"
file = "~/model.gguf"
sha256 = "$(sha256sum "$H/model.gguf" | cut -d' ' -f1)"
size = 4096
quant = "Q8_0"
S
}
run() { # <dir> : one session; prints the runner's output
  env HOME="$T/$1" "$LAB" campaign run "$T/$1/spec.toml" --no-benchmode --skip-ceilings --out "$T/$1/runs" 2>&1
}
records() { grep -c '"warmup":false' "$T/$1/runs/t/runs.jsonl" 2>/dev/null || true; }

kill_and_resume() {
  setup kill 0.0
  setsid env HOME="$T/kill" "$LAB" campaign run "$T/kill/spec.toml" --no-benchmode --skip-ceilings --out "$T/kill/runs" >"$T/kill/log" 2>&1 &
  local pid=$! i before log=$T/kill/runs/t/logs
  # Kill it in the middle of the second measured run: its log exists, its record does not.
  for i in $(seq 300); do
    [[ $(records kill) == 1 && $(find "$log" -name '*.out' ! -name '*warmup*' | wc -l) == 2 ]] && break
    sleep 0.1
  done
  kill -9 -- "-$pid"
  wait "$pid" 2>/dev/null || true
  before=$(records kill)
  [[ $before == 1 ]] || fail "kill: $before records at the kill, want 1"
  # The lock outlives a killed runner and is never broken automatically.
  [[ -s $T/kill/pi-lock ]] || fail "kill: no lock left behind"
  rm "$T/kill/pi-lock"
  # A power cut can also tear the last line.
  printf '{"run_id":"torn","warmup":fal' >>"$T/kill/runs/t/runs.jsonl"
  out=$(run kill) || fail "kill: resume failed: $out"
  grep -q 's02: ended (complete); this session 3 valid / 0 invalid; campaign 4/4 valid, complete' <<<"$out" || fail "kill: $out"
  python3 - "$T/kill/runs/t/runs.jsonl" <<'P' || fail "kill: records"
import json, sys
ids, torn = [], 0
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        torn += 1
        continue
    if not r["warmup"]:
        ids.append(r["run_id"])
        assert r["verdict"]["valid"] and len(r["results"]) == 2, r
assert torn == 1 and len(ids) == len(set(ids)) == 4, (torn, ids)
P
  echo "ok   kill -9 and resume: the cut run is repeated, no run counts twice"
}

cut_off() {
  setup cut 0.0
  # After the warm-up (one finished .out), the next run dies between its two tests.
  (for i in $(seq 300); do [[ $(grep -c '"warmup":true' "$T/cut/runs/t/runs.jsonl" 2>/dev/null) == 1 ]] && break; sleep 0.02; done; touch "$T/cut/cut") &
  out=$(run cut) || fail "cut: $out"
  wait
  grep -q 'this session 4 valid / 1 invalid; campaign 4/4 valid, complete' <<<"$out" || fail "cut: $out"
  grep -q 'INVALID \["engine_exit","tests_missing"\]' <<<"$out" || fail "cut: $out"
  echo "ok   a run cut off half way is invalid and is repeated"
}

gate() {
  setup gate 99.0
  out=$(run gate) || fail "gate: $out"
  grep -q 'this session 0 valid / 12 invalid; campaign 0/4 valid' <<<"$out" || fail "gate: $out"
  grep -q 'canary_p' <<<"$out" || fail "gate: $out"
  echo "ok   a gate failure makes every run invalid, three attempts each"
}

kill_and_resume >"$T/1" & p1=$!
cut_off >"$T/2" & p2=$!
gate >"$T/3" & p3=$!
rc=0
for p in $p1 $p2 $p3; do wait "$p" || rc=1; done
cat "$T"/[123]
exit $rc
