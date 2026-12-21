#!/usr/bin/env bash
# From the laptop (Git Bash), after pi/m6-deploy.sh and with the specs committed:
# queue pi/m6-chain.sh on the Pi to start at the booked time.
#
#   pi/m6-queue.sh "2026-12-22 17:30 +0530" "2026-12-22 21:30 +0530" [budget_min=110]
#
# The second argument is the latest start: the chain looks at ~/pi-lock every
# 15 minutes from the first time and gives up after it (the fallback window
# applies). A stage that does not fit in the budget (minutes from the real
# start) is skipped and logged.
# It uses the runner, membw and peakops already in ~/pi-infer/bin.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
cd "$(dirname "$0")/.."
specs=(m6-decode m6-fusion m6-decode-06b m6-q8)

for s in "${specs[@]}"; do
  git diff --quiet HEAD -- "campaigns/$s.toml" || { echo "campaigns/$s.toml is not committed" >&2; exit 1; }
done
start=$(date -d "${1:?usage: m6-queue.sh <start date> <latest start date> [budget_min]}" +%s)
latest=$(date -d "${2:?usage: m6-queue.sh <start date> <latest start date> [budget_min]}" +%s)
budget=${3:-110}
wait_s=$((start - $(date +%s)))
((wait_s >= 0)) || { echo "$1 is in the past" >&2; exit 1; }
((latest >= start)) || { echo "latest start before start" >&2; exit 1; }

# One line per spec: name, git commit that last touched it, sha256 of the committed blob.
refs=""
for s in "${specs[@]}"; do
  commit=$(git log -1 --format=%H -- "campaigns/$s.toml")
  blob=$(git show "HEAD:campaigns/$s.toml" | sha256sum | cut -d' ' -f1)
  refs+="$s:$commit:$blob "
  "${SCP[@]}" "campaigns/$s.toml" "$PI:pi-infer/campaigns/"
done
# `;` not `&&`: otherwise the backgrounded subshell holds ssh open.
"${SSH[@]}" "cd ~ || exit 1; nohup setsid pi-infer/m6/m6-chain.sh $wait_s $latest $budget $(date +%s%3N) \$(date +%s%3N) $refs \
  >>pi-infer/logs/m6-chain.log 2>&1 </dev/null & sleep 1; tail -1 ~/pi-infer/logs/m6-chain.log"
