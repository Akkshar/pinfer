#!/usr/bin/env bash
# Laptop test (Linux, needs gcc) of m8-block.sh and m8-pace.sh with fake engines and sensors:
# pause and continue, SIGTERM, a dead pacer and a dead block while paused, each stop rule,
# and the order of the two perplexity steps. Takes about a minute; the cases run side by side.
set -u
here=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cat >"$W/e.c" <<'C'
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
int main(int c,char**v){int ds=atoi(getenv("DS")?getenv("DS"):"6");int kl=0;char*b=0;
for(int i=1;i<c;i++){if(!strcmp(v[i],"--kl-divergence"))kl=1;if(!strcmp(v[i],"--kl-divergence-base"))b=v[i+1];}
printf("chunk PPL Same top p\n");fflush(stdout);unsigned long h=7;for(int i=0;i<ds;i++){usleep(100000);h=h*31+i;}
if(b&&!kl){FILE*f=fopen(b,"w");fputs("base",f);fclose(f);}
printf("Same top p\nFinal estimate: PPL = %lu\n",h);return 0;}
C
gcc -O1 -o "$W/engine" "$W/e.c" || exit 1
mk() { # mk <case>: a fake home
  local h=$W/$1 b=$W/$1/pi-infer
  mkdir -p "$b/m8/data" "$b/models" "$b/llama.cpp/build-default/bin" "$h/bin"
  cp "$W/engine" "$b/m8/pinfer-musl"; cp "$W/engine" "$b/llama.cpp/build-default/bin/llama-perplexity"
  cp "$here/m8-block.sh" "$here/m8-pace.sh" "$b/m8/"; chmod +x "$b"/m8/*.sh
  echo x >"$b/m8/data/1.7b-f16.kld"; echo x >"$b/m8/data/wiki.test.raw"; echo test >"$b/m8/COMMIT"
  echo x >"$b/models/qwen3-1.7b-q4_0.gguf"
  (cd "$b" && sha256sum m8/pinfer-musl m8/data/* models/* llama.cpp/build-default/bin/* >m8/SHA256SUMS)
  printf '#!/bin/sh\nexit 0\n' >"$h/bin/sudo"
  printf '#!/bin/sh\ncase $1 in get_throttled) echo throttled=$(cat %s/thr);; measure_clock) echo "frequency(0)=$(cat %s/hz)";; *) echo "temp=50.0'"'"'C";; esac\n' "$h" "$h" >"$h/bin/vcgencmd"
  chmod +x "$h"/bin/*
  echo 60000 >"$h/temp"; echo 0xe0000 >"$h/thr"; echo 2400000000 >"$h/hz"; echo 8000 >"$h/fan"; echo 4 >"$h/cool"
}
start() { # start <case> <seconds to the deadline>: sets pid
  local h=$W/$1
  HOME=$h PATH=$h/bin:$PATH ZONE=$h/temp FAN=$h/fan COOLDEV=$h/cool HOT_S=3 SLOW_S=3 PAUSE_MAX=${PMAX:-60} DS=${DS:-6} \
    bash "$h/pi-infer/m8/m8-block.sh" q4_0 $(($(date +%s) + $2)) >"$h/log" 2>&1 &
  pid=$!
}
engines() { # states of this case's engine processes
  local p; for p in $(pgrep -f "^$W/$1/pi-infer/(m8/pinfer-musl|llama.cpp/build-default/bin/llama-perplexity) "); do ps -o stat= -p "$p" | cut -c1; done | tr -d '\n'
}
left() { pgrep -f "$W/$1/" | grep -vx "$$" | wc -l; }
res() { [[ $2 == "$3" ]] && echo "ok   $1" || { echo "FAIL $1: got '$2', want '$3'"; echo "$1" >>"$W/failed"; }; }
until_state() { local i; for i in {1..60}; do [[ $(engines "$1") == "$2" ]] && return; sleep 0.1; done; }
out() { echo "$W/$1/pi-infer/runs/m8-quality/q4_0"; }

c_pace() { # runs hot and cool in turn, and must give the results of a run that never paused
  mk pace; mk cold; DS=12 start cold 600; local c=$pid
  DS=12 start pace 600; local b=$pid
  (while kill -0 $b 2>/dev/null; do echo 79500 >"$W/pace/temp"; sleep 1.2; echo 67000 >"$W/pace/temp"; sleep 1.2; done) &
  wait $b; res "paced run completes" $? 0; wait $c; res "cold run completes" $? 0
  res "it did pause" "$(($(grep -c ' pause pid ' "$(out pace)"/pace-*.log) > 3))" 1
  res "every pause is resumed" "$(grep -c ' pause pid ' "$(out pace)"/pace-*.log)" "$(grep -c ' resume pid ' "$(out pace)"/pace-*.log)"
  res "cold run never pauses" "$(grep -c ' pause pid ' "$(out cold)"/pace-*.log)" 0
  res "same results" "$(cat "$(out pace)"/{ppl-*,llama-q4*}.log | md5sum)" "$(cat "$(out cold)"/{ppl-*,llama-q4*}.log | md5sum)"
  res "llama's perplexity before pinfer's" "$(grep -oE 'ppl-(llama|pinfer): rc' "$(out pace)/block.log" | tr '\n' ' ')" "ppl-llama: rc ppl-pinfer: rc "
  res "paced: nothing left" "$(left pace)" 0
}
c_paused() { # <case> <what to kill> <signal> <exit code or -> : kill it while the engine is paused
  mk $1; DS=100 start $1 600; local b=$pid v
  until_state $1 S; echo 79000 >"$W/$1/temp"; until_state $1 T; res "$1: engine is paused" "$(engines $1)" T
  case $2 in block) v=$b ;; pacer) v=$(pgrep -P $b -f m8-pace.sh) ;; esac
  kill $3 $v; wait $b 2>/dev/null; local rc=$?
  [[ $4 == - ]] || res "$1: exit code" $rc $4
  sleep 6; res "$1: nothing left" "$(left $1)" 0
}
c_stop() { # <case> <file> <value> <text in the pace log>
  mk $1; DS=100 PMAX=${5:-60} start $1 600; local b=$pid
  until_state $1 S; echo "$3" >"$W/$1/$2"; wait $b; res "$1: exit code" $? 4
  res "$1: reason" "$(grep -c "STOP RULE: .*$4" "$(out $1)"/pace-*.log)" 1; res "$1: nothing left" "$(left $1)" 0
}
c_order() { # llama.cpp's perplexity doesn't fit: pinfer's runs, and a later start finishes the block
  mk order; DS=50 start order 105; wait $pid; res "no time for llama: exit code" $? 5
  res "no time for llama: pinfer ran" "$(grep -oE 'ppl-(llama|pinfer): rc' "$(out order)/block.log")" "ppl-pinfer: rc"
  DS=6 start order 600; wait $pid; res "later start completes" $? 0
  res "later start keeps pinfer's" "$(grep -c 'ppl-pinfer: already done' "$(out order)/block.log")" 1
}
c_rerun() { # a step killed part-way has printed its table header, and must run again
  mk rerun; DS=15 start rerun 600; local b=$pid o i; o=$(out rerun)
  for i in {1..200}; do [[ -s $o/llama-q4_0-vs-f16.log ]] && break; sleep 0.1; done
  kill -TERM $b; wait $b; res "rerun: killed" $? 130
  res "rerun: the cut-off log has the header" "$(grep -c "Same top p" "$o/llama-q4_0-vs-f16.log")" 1
  DS=3 start rerun 600; wait $pid; res "rerun: completes" $? 0
  res "rerun: the killed step ran again" "$(grep -oE 'kld-llama-f16: (rc=0|already)' "$o/block.log")" "kld-llama-f16: rc=0"
  res "rerun: finished steps are kept" "$(grep -c 'kld-base: already done' "$o/block.log")" 1
  res "rerun: inputs checked each time" "$(grep -c ' check: rc=0' "$o/block.log")" 2
}
c_pace & c_order & c_rerun &
c_paused term block -TERM 130 & c_paused deadpacer pacer -KILL 4 & c_paused deadblock block -KILL - &
c_stop bit thr 0xe0004 "throttle word 0xe0004" & c_stop toohot temp 83000 "at or above" &
c_stop slow hz 1500000000 "clock" & c_stop fan fan 0 "fan stopped" & c_stop stuck temp 79000 "after a pause of 4 s" 4 &
wait
[[ -e $W/failed ]] && { echo FAILED; exit 1; }
echo "all passed"
