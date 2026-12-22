#!/usr/bin/env bash
# Keep a quality run cool, and stop it when the Pi is not healthy. Started by m8-block.sh.
#
#   m8-pace.sh <block pid> <file with the current step's pid> <log> <engine path>...
#
# At HOT it pauses (SIGSTOP) the engine, at COOL it continues it (SIGCONT). That changes when
# the work runs, not what it computes. The engine is the process at the end of the step's own
# child chain, and only if its executable is one of the given paths; nothing is found by name.
# Every exit continues the engine. Exit codes: 0 the block ended, 10 stop rule (see the log).
# Stop rule: a pause of PAUSE_MAX s; HOT_LIMIT for HOT_S s; throttle bit 0, 1 or 2 in a sample;
# clock below 2.0 GHz for SLOW_S s; fan stopped or gone for 3 samples.
set -u
block=$1 stepf=$2 log=$3
shift 3
engines=("$@")
HOT=${HOT:-78000} COOL=${COOL:-68000} HOT_LIMIT=${HOT_LIMIT:-82000}
HOT_S=${HOT_S:-30} SLOW_S=${SLOW_S:-60} PAUSE_MAX=${PAUSE_MAX:-600}
ZONE=${ZONE:-/sys/class/thermal/thermal_zone0/temp}
COOLDEV=${COOLDEV:-/sys/class/thermal/cooling_device0/cur_state}
FAN=${FAN:-$(ls /sys/class/hwmon/hwmon*/fan1_input 2>/dev/null | head -1)}
eng= n=0 paused_ms=0 t0=0 hot0=0 slow0=0 nofan=0 temp=0
ms() { echo $((${EPOCHREALTIME/./} / 1000)); }
begin=$(ms)
say() { echo "$(date -u +%FT%TZ) $*" >>"$log"; }
deg() { printf '%d.%d C' $((temp / 1000)) $((temp % 1000 / 100)); }
is_engine() {
  local exe e
  exe=$(readlink "/proc/$1/exe" 2>/dev/null) || return 1
  for e in "${engines[@]}"; do [[ $exe == "$(realpath "$e")" ]] && return 0; done
  return 1
}
find_engine() { # prints the engine's pid, walking down from the block's own step
  local p c
  p=$(cat "$stepf" 2>/dev/null) || return 1
  [[ $p =~ ^[0-9]+$ && $(ps -o ppid= -p "$p" | tr -d ' ') == "$block" ]] || return 1
  while c=$(pgrep -P "$p" | head -1) && [[ -n $c ]]; do p=$c; done
  is_engine "$p" && echo "$p"
}
go() { # continue the paused engine
  [[ -n $eng ]] || return
  is_engine "$eng" && kill -CONT "$eng" 2>/dev/null
  local d=$(($(ms) - t0))
  paused_ms=$((paused_ms + d)) n=$((n + 1))
  say "resume pid $eng at $(deg) after $((d / 1000)).$(printf %03d $((d % 1000))) s"
  eng=
}
finish() {
  go
  say "pace end: $n pauses, $((paused_ms / 1000)) s paused of $((($(ms) - begin) / 1000)) s"
}
trap finish EXIT
trap 'exit 130' INT TERM HUP
stop() { say "STOP RULE: $*"; exit 10; }

say "pace start: pause at $HOT, continue at $COOL"
while kill -0 "$block" 2>/dev/null; do
  now=$EPOCHSECONDS
  temp=$(<"$ZONE") || stop "no temperature reading"
  thr=$(vcgencmd get_throttled) hz=$(vcgencmd measure_clock arm)
  thr=${thr#throttled=} hz=${hz#*=}
  [[ $thr =~ ^0x[0-9a-fA-F]+$ && $hz =~ ^[0-9]+$ && $temp =~ ^[0-9]+$ ]] || stop "bad reading: $temp $thr $hz"
  rpm=$(cat "$FAN" 2>/dev/null) || rpm=0
  ((thr & 7)) && stop "throttle word $thr at $(deg)"
  if ((temp >= HOT_LIMIT)); then
    ((hot0)) || hot0=$now
    ((now - hot0 >= HOT_S)) && stop "$(deg), at or above the limit for $HOT_S s"
  else hot0=0; fi
  if ((hz < 2000000000)); then
    ((slow0)) || slow0=$now
    ((now - slow0 >= SLOW_S)) && stop "clock $hz Hz, low for $SLOW_S s"
  else slow0=0; fi
  if [[ ! -e $COOLDEV ]] || ((rpm < 500)); then nofan=$((nofan + 1)); else nofan=0; fi
  ((nofan >= 3)) && stop "fan stopped or gone ($rpm rpm)"
  if [[ -n $eng ]]; then
    if ((temp <= COOL)); then go
    elif (($(ms) - t0 >= PAUSE_MAX * 1000)); then stop "still $(deg) after a pause of $PAUSE_MAX s"; fi
  elif ((temp >= HOT)) && e=$(find_engine) && kill -STOP "$e" 2>/dev/null; then
    eng=$e t0=$(ms)
    say "pause pid $eng at $(deg)"
  fi
  sleep 0.5
done
# The block is gone without its cleanup (kill -9): don't leave its step running without a lock.
go
s=$(cat "$stepf" 2>/dev/null)
if [[ $s =~ ^[0-9]+$ && $(ps -o comm=,pgid= -p "$s" | tr -s ' ') == "timeout $s" ]]; then
  say "the block died; ending its step $s"
  kill -TERM -- "-$s"
fi
