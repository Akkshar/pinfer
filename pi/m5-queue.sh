#!/usr/bin/env bash
# From the laptop (Git Bash), after pi/m5-deploy.sh and with the spec committed:
# queue pi/m5-chain.sh on the Pi to start at the booked time.
#
#   pi/m5-queue.sh "2026-12-21 09:00 +0530"
#
# It uses the runner, membw and peakops already in ~/pi-infer/bin, so a
# neighbouring campaign's setup is left as it was.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
cd "$(dirname "$0")/.."
spec=campaigns/m5-decode.toml

git diff --quiet HEAD -- "$spec" || { echo "$spec is not committed" >&2; exit 1; }
commit=$(git log -1 --format=%H -- "$spec")
blob=$(git show "HEAD:$spec" | sha256sum | cut -d' ' -f1)
wait_s=$(($(date -d "${1:?usage: m5-queue.sh <date>}" +%s) - $(date +%s)))
((wait_s >= 0)) || { echo "$1 is in the past" >&2; exit 1; }

"${SCP[@]}" "$spec" "$PI:pi-infer/campaigns/"
# `;` not `&&`: otherwise the backgrounded subshell holds ssh open.
"${SSH[@]}" "cd ~ || exit 1; nohup setsid pi-infer/m5/m5-chain.sh $wait_s $(date +%s%3N) \$(date +%s%3N) $commit $blob \
  >>pi-infer/logs/m5-chain.log 2>&1 </dev/null & sleep 1; tail -1 ~/pi-infer/logs/m5-chain.log"
