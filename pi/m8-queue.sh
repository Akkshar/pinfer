#!/usr/bin/env bash
# From the laptop (Git Bash), after pi/m8-deploy.sh: queue pi/m8-chain.sh on the Pi.
#
#   pi/m8-queue.sh "2026-12-23 21:30 +0530" "2026-12-24 00:30 +0530" <budget_min> <quant>...
#
# The dates are the start and the latest start (see m8-chain.sh). "now" works for the start.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
usage='usage: m8-queue.sh <start> <latest start> <budget_min> <q4_0|q8_0>...'
start=$(date -d "${1:?$usage}" +%s) latest=$(date -d "${2:?$usage}" +%s) budget=${3:?$usage}
shift 3
(($#)) || { echo "$usage" >&2; exit 2; }
for q in "$@"; do [[ $q =~ ^q[48]_0$ ]] || { echo "bad quant $q" >&2; exit 2; }; done
[[ $budget =~ ^[0-9]+$ ]] || { echo "bad budget $budget" >&2; exit 2; }
wait_s=$((start - $(date +%s)))
((wait_s > -60)) || { echo "the start is in the past" >&2; exit 1; }
((wait_s < 0)) && wait_s=0
((latest >= start)) || { echo "latest start before start" >&2; exit 1; }
ssh -o HostKeyAlias=172.16.99.10 "$PI" "cd ~ || exit 1; mkdir -p pi-infer/logs
  nohup setsid pi-infer/m8/m8-chain.sh $wait_s $latest $budget $* >>pi-infer/logs/m8-chain.log 2>&1 </dev/null &
  sleep 1; tail -1 ~/pi-infer/logs/m8-chain.log"
