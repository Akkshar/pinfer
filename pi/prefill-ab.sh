#!/usr/bin/env bash
# On the Pi, in ~/pi-infer/ab-prefill: the prefill changes of the
# prefill-threads branch against M9's binary. Exploratory: not a campaign, and
# no llama.cpp in it.
#
#   ~/pi-infer/bin/pi-lock run pi-infer "prefill A/B" -- ~/pi-infer/ab-prefill/prefill-ab.sh
#
# base = M9 blocks A and B (4125c31's engine), rows = de69472, attn = 77bd1bf.
# dec = attn plus the decode attention split over the KV heads; its stages are
# dsame, dtg, ddeep and dprof (STAGES="tests dsame dtg ddeep dprof" COOL=57000).
# kv = dec plus the per-head cache layout:
# OLD=dec NEW=kv STAGES="tests dsame dtg dpp ddeep dprof" COOL=57000.
# gaps = the engine before the fast-math branch, fma = plus fused multiply-add,
# fast = plus the vector exp. Both change output bits, so no "same" stage:
# STAGES="tests fpp ftg" COOL=57000. More rounds of one fpp cell:
# STAGES=fpp FROM=7 ROUNDS=9 ONLY=1.7b-q8_0 COOL=55000.
# A run counts if its peak is below 75 C and no throttle bit is set. A
# watchdog kills a run at 78.5 C, before the firmware's 80 C limit: a throttle
# bit would stay set until the next reboot.
set -euo pipefail
cd "$HOME/pi-infer/ab-prefill"
STAGES=${STAGES:-"tests same pp tg prof deep"}
ROUNDS=${ROUNDS:-6}
COOL=${COOL:-60000}
OLD=${OLD:-attn} NEW=${NEW:-dec}
M=$HOME/pi-infer/models
declare -A BIN=([base]=$HOME/pi-infer/m9/pinfer-musl [rows]=./pinfer-rows [attn]=./pinfer-attn [prof]=./pinfer-attn-prof [dec]=./pinfer-dec [decprof]=./pinfer-dec-prof [kv]=./pinfer-kv [kvprof]=./pinfer-kv-prof [gaps]=./pinfer-gaps [fma]=./pinfer-fma [fast]=./pinfer-fast)
cpus=([1]=3 [2]=2,3 [3]=1,2,3 [4]=0-3)
temp() { cat /sys/class/thermal/thermal_zone0/temp; }
thr() { vcgencmd get_throttled | cut -d= -f2; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
cool() { sleep 5; for _ in $(seq 60); do (($(temp) < COOL)) && return 0; sleep 3; done; echo "warning: still $(temp) mC"; }
# run <stage> <round> <binary> <model> <threads> <bench arguments...>
run() {
  local st=$1 r=$2 b=$3 m=$4 t=$5 pid x peak=0 killed=0 t0; shift 5
  cool; t0=$(temp)
  taskset -c "${cpus[$t]}" "${BIN[$b]}" bench -m "$M/qwen3-$m.gguf" -t "$t" -r 1 -o jsonl "$@" >run.out 2>run.err &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    x=$(temp); ((x > peak)) && peak=$x
    ((x >= 78500)) && { kill $pid; killed=1; break; }
    sleep 0.25
  done
  wait $pid || echo "exit $?: $(tail -1 run.err)"
  x=$(thr)
  echo "RUN stage=$st round=$r bin=$b model=$m T=$t start_mC=$t0 peak_mC=$peak throttled=$x killed=$killed args=$*"
  cat run.out
  [[ $x == 0x0 ]] || { echo "THROTTLE BIT SET, stopping"; exit 4; }
}
[[ $(thr) == 0x0 ]] || { echo "throttled before the start"; exit 4; }
# The signal traps matter: without them a time limit's SIGTERM to the whole
# group often ends the shell before its EXIT trap, and benchmode stays on.
trap 'exit 143' TERM INT HUP
trap 'sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
sudo -n /usr/local/sbin/pinfer-benchmode on
uname -r; date -Is; cat COMMITS ~/pi-infer/m9/COMMIT; sha256sum pinfer-* ~/pi-infer/m9/pinfer-musl
read -ra MODELS <<<"${ONLY:-1.7b-q8_0 1.7b-q4_0 0.6b-q8_0 0.6b-q4_0}"
for m in "${MODELS[@]}"; do [[ -r $M/qwen3-$m.gguf ]] || { echo "no $m"; exit 2; }; done

if want tests; then
  for k in kernels model; do ./test-pinfer-$k --quiet 2>&1 | tail -3; done
fi
# same <binary> <threads>...: its outputs on so many threads against base's on
# one, for every model. (dump runs on one thread unless told otherwise.)
same() {
  local b=$1 m t; shift
  dump() { rm -rf "dump-$1"; taskset -c "${cpus[$3]}" "${BIN[$1]}" dump --threads "$3" --numerics quant --prompts prompts.json --out "dump-$1" "$M/qwen3-$2.gguf" >/dev/null
    (cd "dump-$1" && find . -type f -name '*.npy' | sort | xargs sha256sum >"../$1.sums"); }
  for m in "${MODELS[@]}"; do
    dump base "$m" 1
    for t in "$@"; do
      dump "$b" "$m" "$t"
      cmp base.sums "$b.sums" && echo "SAME $m $b T=$t $(wc -l <"$b.sums") files" || echo "DIFFERENT $m $b T=$t"
    done
  done
  rm -rf dump-base "dump-$b"
}
if want same; then same attn 1 2 3 4; fi
if want dsame; then same "$NEW" 1 2 3 4; fi
if want pp; then
  order=("base rows attn" "attn base rows" "rows attn base" "attn rows base" "base attn rows" "rows base attn")
  for r in $(seq "$ROUNDS"); do
    for m in "${MODELS[@]}"; do
      for b in ${order[$(((r - 1) % 6))]}; do run pp "$r" $b "$m" 4 -p 512 -n 0; done
    done
  done
fi
if want tg; then
  for r in 1 2 3 4; do
    ((r % 2)) && o="base attn" || o="attn base"
    for b in $o; do run tg "$r" $b 1.7b-q4_0 2 -p 0 -n 48; done
  done
fi
if want prof; then
  for m in 1.7b-q4_0 0.6b-q4_0; do run prof 1 prof "$m" 4 -p 512 -n 0 --prof; done
fi
if want deep; then
  for b in base attn; do for m in 1.7b-q4_0 1.7b-q8_0; do run deep 1 $b "$m" 4 -p 2048 -n 0 --no-warmup; done; done
  run deepprof 1 prof 1.7b-q4_0 3 -p 0 -n 12 -d 2048 --prof --no-warmup
fi
if want dtg; then
  for r in 1 2 3; do
    ((r % 2)) && o="$OLD $NEW" || o="$NEW $OLD"
    for t in 2 3; do for b in $o; do run dtg "$r" $b 1.7b-q4_0 $t -p 0 -n 48; done; done
  done
fi
if want dpp; then
  for r in 1 2 3; do
    ((r % 2)) && o="$OLD $NEW" || o="$NEW $OLD"
    for m in 1.7b-q4_0 0.6b-q4_0; do for b in $o; do run dpp "$r" $b "$m" 4 -p 512 -n 0; done; done
  done
fi
if want ddeep; then
  for r in 1 2 3; do
    ((r % 2)) && o="$OLD $NEW" || o="$NEW $OLD"
    for m in "${MODELS[@]}"; do for b in $o; do run ddeep "$r" $b "$m" 3 -p 0 -n 24 -d 2048 --no-warmup; done; done
    ((r < 3)) && for b in $o; do run ddeep "$r" $b 1.7b-q4_0 2 -p 0 -n 24 -d 2048 --no-warmup; done
  done
fi
if want fpp || want ftg; then
  order=("gaps fma fast" "fast gaps fma" "fma fast gaps" "fast fma gaps" "gaps fast fma" "fma gaps fast")
  for r in $(seq "${FROM:-1}" "$ROUNDS"); do
    for m in "${MODELS[@]}"; do for b in ${order[$(((r - 1) % 6))]}; do
      if want fpp; then run fpp "$r" $b "$m" 4 -p 512 -n 0; fi
    done; done
    for m in 1.7b-q8_0 1.7b-q4_0; do for b in ${order[$(((r - 1) % 6))]}; do
      if want ftg; then run ftg "$r" $b "$m" 2 -p 0 -n 48; fi
    done; done
  done
fi
if want dprof; then run dprof 1 "${NEW}prof" 1.7b-q4_0 3 -p 0 -n 48 -d 2048 --prof --no-warmup; fi
echo "ALL DONE $(date -Is) $(temp) mC throttled=$(thr)"
