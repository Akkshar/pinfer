#!/usr/bin/env bash
# On the Pi, in ~/pi-infer/ab-q4 (put there by pi/q4-deploy.sh): the GEMM
# changes of the q4-kernel branch against M9's binary. Exploratory: not a
# campaign, and no llama.cpp in it.
#
#   ~/pi-infer/bin/pi-lock run pi-infer "Q4 kernel A/B" -- ~/pi-infer/ab-q4/q4-ab.sh
#
# old = M9's binary, add = sums become floats by an add instead of scvtf,
# new = add plus full tiles that keep their sums in the output. big = new run
# with blocking 1,2,128,128 instead of 1,2,64,64. That blocking was picked
# before this test, from M7's window 1 (nc and kc of 128 were the fastest there
# for the tiles that tried them).
#
# Decision rule, set before the run: a change stays only if every dump is
# byte-identical and pp512 at T=4 gains at least 2 % (harness/q4_ab.py).
# A run counts if its peak is below 75 C and no throttle bit is set. A
# watchdog kills a run at 78.5 C, before the firmware's 80 C limit: a throttle
# bit would stay set until the next reboot.
set -euo pipefail
cd "${AB_DIR:-$HOME/pi-infer/ab-q4}"
STAGES=${STAGES:-"tests cost gemm same pp"}
ROUNDS=${ROUNDS:-6}
COOL=${COOL:-55000}
STOP_BY=${STOP_BY:-}   # "09:55": start no new run after it
M=$HOME/pi-infer/models
TEMP=${TEMP_FILE:-/sys/class/thermal/thermal_zone0/temp}
BIG=1,2,128,128
cpus=([1]=3 [2]=2,3 [3]=1,2,3 [4]=0-3)
temp() { cat "$TEMP"; }
thr() { vcgencmd get_throttled | cut -d= -f2; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
late() { [[ -n $STOP_BY && $(date +%H:%M) > $STOP_BY ]]; }
cool() { for _ in $(seq 100); do (($(temp) < COOL)) && return 0; sleep 2; done; echo "warning: still $(temp) mC"; }
# run <label> <threads> <command...>: pinned, watched, its output on stdout.
run() {
  local label=$1 t=$2 pid x peak=0 killed=0 t0; shift 2
  if late; then echo "SKIPPED $label: past $STOP_BY"; return 0; fi
  cool; t0=$(temp)
  taskset -c "${cpus[$t]}" "$@" >run.out 2>run.err &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    x=$(temp); ((x > peak)) && peak=$x
    ((x >= 78500)) && { kill $pid; killed=1; break; }
    sleep 0.2
  done
  wait $pid || echo "FAILED $label exit $?: $(tail -1 run.err)"
  x=$(thr)
  echo "RUN $label T=$t start_mC=$t0 peak_mC=$peak throttled=$x killed=$killed"
  cat run.out
  [[ $x == 0x0 ]] || { echo "THROTTLE BIT SET, stopping"; exit 4; }
}
[[ $(thr) == 0x0 ]] || { echo "throttled before the start"; exit 4; }
MODELS=(1.7b-q4_0 1.7b-q8_0 0.6b-q4_0 0.6b-q8_0)
for m in "${MODELS[@]}"; do [[ -r $M/qwen3-$m.gguf ]] || { echo "no $m"; exit 2; }; done
sudo -n /usr/local/sbin/pinfer-benchmode on
trap 'sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
uname -r; date -Is; cat COMMITS; sha256sum pinfer-old pinfer-add pinfer-new peakops

if want tests; then
  for k in kernels model; do ./test-pinfer-$k --quiet 2>&1 | tail -3; done
fi
if want cost; then
  run "stage=cost" 1 ./peakops --kernel sdot,cost --threads 1 --reps 5 --ms 200 --pmu
fi
if want gemm; then
  for r in 1 2; do
    ((r % 2)) && o="old add new" || o="new add old"
    for ty in q4_0 q8_0; do for shape in 6144x2048 2048x6144 2048x2048 1024x2048; do for t in 1 4; do
      for b in $o; do
        extra=(--blocking 1,2,64,64)
        [[ $b == new ]] && extra+=(--blocking 1,2,128,64 --blocking "$BIG")
        run "stage=gemm round=$r bin=$b" $t ./pinfer-$b gemm --ty $ty --rows "${shape%x*}" --cols "${shape#*x}" \
          --tokens 512 -t $t -r 3 --ms 200 "${extra[@]}"
      done
    done; done; done
  done
fi
if want same; then
  # The logits of each binary in SAME on 1 and 4 threads against old's on one.
  # dump has no --gemm-blocking: a blocking is compared by a binary that has it
  # as its default (SAME=big: pinfer-big, built from the commit that adopts it).
  dump() { rm -rf "dump-$1"; taskset -c "${cpus[$4]}" ./pinfer-"$2" dump --threads "$4" --numerics quant --prompts prompts.json --out "dump-$1" "$M/qwen3-$3.gguf" >/dev/null
    (cd "dump-$1" && find . -type f -name '*.npy' | sort | xargs sha256sum >"../$1.sums"); }
  for m in "${MODELS[@]}"; do
    if late; then echo "SKIPPED same $m: past $STOP_BY"; continue; fi
    cool; dump old old "$m" 1
    for b in ${SAME:-new}; do for t in 1 4; do
      cool; dump new "$b" "$m" $t
      cmp old.sums new.sums && echo "SAME $m T=$t $(wc -l <new.sums) files bin=$b" || echo "DIFFERENT $m T=$t bin=$b"
    done; done
  done
  rm -rf dump-old dump-new
fi
if want pp; then
  order=("old new big" "big old new" "new big old" "big new old" "old big new" "new old big")
  for r in $(seq "$ROUNDS"); do
    for m in 1.7b-q4_0 1.7b-q8_0 0.6b-q4_0; do
      for b in ${order[$(((r - 1) % 6))]}; do
        bin=$b; extra=(--gemm-blocking 1,2,64,64)
        [[ $b == big ]] && { bin=new; extra=(--gemm-blocking "$BIG"); }
        run "stage=pp round=$r bin=$b model=$m" 4 ./pinfer-$bin bench -m "$M/qwen3-$m.gguf" -t 4 -r 1 -o jsonl -p 512 -n 0 "${extra[@]}"
      done
    done
  done
fi
echo "ALL DONE $(date -Is) $(temp) mC throttled=$(thr)"
