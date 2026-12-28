#!/usr/bin/env bash
# On the Pi, in ~/pi-infer/ab-prefill: wait for a booked slot, then run
# prefill-ab.sh under the pi-lock.
#
#   STAGES="tests fpp ftg" COOL=57000 setsid nohup ./ab-queue.sh <start_s> <latest_s> <stop_s> </dev/null >/dev/null 2>&1 &
#
# The three times are seconds from now: the Pi's clock is wrong, so they are
# counted on its uptime. It gives up if the lock is not free by <latest_s>, or
# if the Pi is not as it should be; at <stop_s> the run is ended. It never
# breaks a lock. A reboot of the Pi ends the wait. Log: ab-queue.log, ab.log.
set -u
cd "$(dirname "$0")" || exit 1
[[ $# -eq 3 ]] && (($1 <= $2 && $2 < $3)) || { echo "usage: ab-queue.sh <start_s> <latest_s> <stop_s>" >&2; exit 2; }
KERNEL=${KERNEL:-6.12.105-lab+}
GOV=${GOV:-/sys/devices/system/cpu/cpufreq/policy0/scaling_governor}
PI_LOCK_BIN=${PI_LOCK_BIN:-$HOME/pi-infer/bin/pi-lock}
POLL=${POLL:-60}
MIN_LEFT=${MIN_LEFT:-1800} # less time than this is not worth a start
up() { local u _; read -r u _ </proc/uptime; echo "${u%.*}"; }
T0=$(up)
now() { echo $(($(up) - T0)); }
say() { echo "+$(now)s $*" >>ab-queue.log; }
exec 9>ab-queue.lock
flock -n 9 || { say "GIVE UP: another queue is waiting"; exit 1; }
sha256sum -c --quiet SHA256SUMS >>ab-queue.log 2>&1 || { say "GIVE UP: a file differs from SHA256SUMS"; exit 1; }
say "waiting, pid $$: start +$1s, latest +$2s, stop +$3s; stages: ${STAGES:-default}"
while (($(now) < $1)); do
  r=$(($1 - $(now)))
  sleep $((r < POLL ? r : POLL)) 9>&-
done
until "$PI_LOCK_BIN" status >/dev/null 2>&1; do
  (($(now) >= $2)) && { say "GIVE UP: lock still held: $("$PI_LOCK_BIN" status 2>&1 | head -1)"; exit 1; }
  sleep "$POLL" 9>&-
done
[[ $(uname -r) == "$KERNEL" ]] || { say "GIVE UP: kernel $(uname -r)"; exit 1; }
[[ $(vcgencmd get_throttled) == throttled=0x0 ]] || { say "GIVE UP: $(vcgencmd get_throttled)"; exit 1; }
[[ $(cat "$GOV") == ondemand ]] || { say "GIVE UP: governor $(cat "$GOV")"; exit 1; }
left=$(($3 - $(now)))
((left >= MIN_LEFT)) || { say "GIVE UP: only ${left}s left"; exit 1; }
say "start, at most ${left}s"
"$PI_LOCK_BIN" run pi-infer "fast-math A/B" -- timeout -k 20 "$left" ./prefill-ab.sh >ab.log 2>&1 9>&-
rc=$?
# Safety net: prefill-ab.sh turns benchmode off itself, also when it is stopped.
if [[ $(cat "$GOV") != ondemand ]] && "$PI_LOCK_BIN" acquire pi-infer "benchmode off" >/dev/null 2>&1; then
  sudo -n /usr/local/sbin/pinfer-benchmode off
  say "benchmode was still on: turned off"
  "$PI_LOCK_BIN" release pi-infer >/dev/null 2>&1
fi
say "ended, exit $rc; $("$PI_LOCK_BIN" status 2>&1 | head -1); $(vcgencmd get_throttled); governor $(cat "$GOV")"
