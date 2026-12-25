#!/usr/bin/env bash
# On the Pi (METHOD.md §9, §11), under the pi-lock: M9's measurements that are not
# campaign cells.
#
#   STAGES="tests prof load" pi-lock run pi-infer "M9 extras" -- ~/pi-infer/m9v3/m9-extras.sh
#
#   tests  the unit-test binaries on the A76, NEON and forced scalar.
#   same   the logits, layer outputs and greedy tokens of the campaign's binary
#          on 1-4 threads against the previous campaign's (m9v2) on one, for all
#          four models. Only 16 of 16 byte-identical write SAME, which holds
#          the binary's sha256; m9-chain.sh starts no campaign without it.
#   prof   per-op profile of pp512 and tg128 with the `prof` build (timers on;
#          never compared with llama.cpp), 1.7B and 0.6B, T=1..4.
#   load   time from process start to the end of a one-token prompt, the same
#          definition for both engines, 5 rounds: warm (file in the page cache)
#          and cold (its pages dropped first with `dd iflag=nocache count=0`,
#          which needs no root; m9-cached.py records how much was still cached).
# Every timed line is bracketed by temperature and throttle readings.
set -euo pipefail
cd "$HOME/pi-infer/m9v3"
STAGES=${STAGES:-"tests prof load"}
MODELS=$HOME/pi-infer/models
LD=$HOME/pi-infer/llama.cpp/build-default/bin/llama-bench
temp() { cat /sys/class/thermal/thermal_zone0/temp; }
state() { echo "state temp_mC=$(temp) throttled=$(vcgencmd get_throttled | cut -d= -f2) arm_hz=$(vcgencmd measure_clock arm | cut -d= -f2)"; }
cool() {
  for _ in $(seq 120); do
    (($(temp) <= 55000)) && return 0
    sleep 5
  done
  echo "warning: still $(temp) mC after 10 minutes; carrying on"
}
want() { [[ " $STAGES " == *" $1 "* ]]; }
trap 'sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
trap 'exit 143' INT TERM HUP
sudo -n /usr/local/sbin/pinfer-benchmode on
uname -r
cat COMMIT
state
cpus=([1]=3 [2]=2,3 [3]=1,2,3 [4]=0-3)

if want tests; then
  for t in ./test-*; do
    echo "-- $t"
    "$t" --quiet 2>&1 | tail -3
    echo "-- $t, forced scalar"
    PINFER_ISA=scalar "$t" --quiet 2>&1 | tail -3
  done
fi

if want same; then
  rm -f SAME
  sha=$(sha256sum <pinfer-musl | cut -c1-64) good=0
  echo "same: pinfer-musl $sha against $(cat ../m9v2/COMMIT) $(sha256sum <../m9v2/pinfer-musl | cut -c1-64)"
  dump() { # <name> <binary> <model> <threads>
    rm -rf "dump-$1"
    taskset -c "${cpus[$4]}" "$2" dump --threads "$4" --numerics quant --prompts ../ab-prefill/prompts.json \
      --out "dump-$1" "$MODELS/$3.gguf" >/dev/null
    (cd "dump-$1" && find . -type f -name '*.npy' | sort | xargs -r sha256sum) >"$1.sums"
    [[ -s $1.sums ]] || { echo "no output from $2"; exit 3; }
  }
  for m in qwen3-1.7b-q8_0 qwen3-1.7b-q4_0 qwen3-0.6b-q8_0 qwen3-0.6b-q4_0; do
    cool
    dump old ../m9v2/pinfer-musl "$m" 1
    for t in 1 2 3 4; do
      cool
      dump new ./pinfer-musl "$m" "$t"
      if cmp -s old.sums new.sums; then
        echo "SAME $m T=$t $(wc -l <new.sums) files"
        good=$((good + 1))
      else
        echo "DIFFERENT $m T=$t"
      fi
    done
  done
  rm -rf dump-old dump-new old.sums new.sums
  state
  ((good == 16)) || { echo "only $good of 16 identical"; exit 3; }
  echo "$sha" >SAME
fi

if want prof; then
  for m in qwen3-1.7b-q8_0 qwen3-1.7b-q4_0 qwen3-0.6b-q8_0 qwen3-0.6b-q4_0; do
    for t in 1 2 3 4; do
      cool
      state
      echo "prof model=$m T=$t"
      taskset -c "${cpus[$t]}" ./pinfer-musl-prof bench -m "$MODELS/$m.gguf" -p 512 -n 128 -r 1 -t "$t" -o jsonl --fuse all --prof
      state
    done
  done
fi

if want load; then
  echo "== load: wall time of a one-token prompt without warm-up, T=4"
  args=(-t 4 -p 1 -n 0 -r 1 -o jsonl --no-warmup)
  cached() { python3 ./m9-cached.py "$1" || true; }
  one() { # <cache> <engine> <model> <round>
    local f=$MODELS/$3.gguf t0 t1 rc=0 c
    if [[ $1 == cold ]]; then dd if="$f" iflag=nocache count=0 status=none; else cat "$f" >/dev/null; fi
    cool
    c=$(cached "$f")
    state
    t0=$(date +%s%N)
    if [[ $2 == pinfer ]]; then
      taskset -c 0-3 ./pinfer-musl bench -m "$f" "${args[@]}" --fuse all >load.out 2>load.err || rc=$?
    else
      OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-3 "$LD" -m "$f" "${args[@]}" \
        -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 >load.out 2>load.err || rc=$?
    fi
    t1=$(date +%s%N)
    echo "load {\"cache\":\"$1\",\"engine\":\"$2\",\"model\":\"$3\",\"round\":$4,\"wall_ms\":$(((t1 - t0) / 1000000)),\"rc\":$rc,\"cached_bytes_before\":${c:-null},\"file_bytes\":$(stat -c %s "$f")}"
    ((rc == 0)) || tail -5 load.err
    grep '^{' load.out || true
    state
  }
  for r in 1 2 3 4 5; do
    for m in qwen3-0.6b-q4_0 qwen3-0.6b-q8_0 qwen3-1.7b-q4_0 qwen3-1.7b-q8_0; do
      for c in warm cold; do
        # Alternate which engine goes first.
        if ((r % 2)); then order=(pinfer llama-default); else order=(llama-default pinfer); fi
        for e in "${order[@]}"; do one $c "$e" $m "$r"; done
      done
    done
  done
  rm -f load.out load.err
fi
echo "== done"
