#!/usr/bin/env bash
# From the laptop (Git Bash), after pi/v4-deploy.sh: queue pi/v4-chain.sh on the Pi.
#
#   STAGES="check pilot day1" pi/v4-queue.sh <start> <latest start> <stop by>
#   STAGES="day2"             pi/v4-queue.sh ...        at least 12 h after day 1's last run (v4g: any time after it)
#   CAMPAIGN=v4g STAGES=...   the generation campaign (docs/campaign-v4g.md), after pi/v4g-push.sh; same stages
#   e.g. pi/v4-queue.sh "2027-01-04 13:00 +0530" "2027-01-04 13:30 +0530" "2027-01-04 16:30 +0530"
#
# DRY_RUN=1 prints the call and leaves the Pi alone. The specs must be committed, unmodified and frozen.
# The Pi needs a throttle word of 0x0: the chain checks that, and never reboots.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
cd "$(dirname "$0")/.."
[[ $# -eq 3 && -n ${STAGES:-} ]] || { sed -n '2,7p' "$0" >&2; exit 2; }
C=${CAMPAIGN:-v4p}
case $C in
v4p) dir=m9v4 log=v4-chain.log parts=("") ;;
v4g) dir=v4g log=v4g-chain.log parts=(-tg128 -d2048) ;;
*) echo "unknown campaign: $C" >&2; exit 2 ;;
esac
specs=()
for s in $STAGES; do
  case $s in
  check) ;;
  pilot) specs+=("pilot-$C") ;;
  day1 | day2) for p in "${parts[@]}"; do specs+=("results-$C-$s$p"); done ;;
  *) echo "unknown stage: $s" >&2; exit 2 ;;
  esac
done
start=$(date -d "$1" +%s) latest=$(date -d "$2" +%s) stop=$(date -d "$3" +%s)
((start >= $(date +%s) - 60)) || { echo "$1 is in the past" >&2; exit 1; }
((latest >= start && stop > latest)) || { echo "want start <= latest < stop by" >&2; exit 1; }
refs=""
for s in ${specs[@]+"${specs[@]}"}; do
  git diff --quiet HEAD -- "campaigns/$s.toml" || { echo "campaigns/$s.toml is not committed" >&2; exit 1; }
  commit=$(git log -1 --format=%H -- "campaigns/$s.toml")
  [[ -n $commit ]] || { echo "campaigns/$s.toml is not in git" >&2; exit 1; }
  # A here-string, not a pipe: with pipefail, grep -q could fail git with a SIGPIPE.
  if grep -q '^# DRAFT' <<<"$(git show "HEAD:campaigns/$s.toml")"; then
    echo "campaigns/$s.toml is still a draft" >&2
    exit 1
  fi
  refs+="$s:$commit:$(git show "HEAD:campaigns/$s.toml" | sha256sum | cut -d' ' -f1) "
done
if [[ ${DRY_RUN:-} == 1 ]]; then echo "CAMPAIGN=$C STAGES='$STAGES' $dir/v4-chain.sh $start $latest $stop <laptop_ms> <pi_ms> $refs"; exit 0; fi
# The committed blob, not the working copy (which may have CRLF line ends).
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for s in ${specs[@]+"${specs[@]}"}; do git show "HEAD:campaigns/$s.toml" >"$tmp/$s.toml"; done
((${#specs[@]})) && "${SCP[@]}" "$tmp"/*.toml "$PI:pi-infer/campaigns/"
# `;` not `&&`: otherwise the backgrounded subshell holds ssh open.
"${SSH[@]}" "cd ~ || exit 1; CAMPAIGN=$C STAGES='$STAGES' nohup setsid pi-infer/$dir/v4-chain.sh $start $latest $stop $(date +%s%3N) \$(awk '{printf \"%d\", \$1 * 1000}' /proc/uptime) $refs \
  >>pi-infer/logs/$log 2>&1 </dev/null & sleep 1; tail -1 ~/pi-infer/logs/$log"
