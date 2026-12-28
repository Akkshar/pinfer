#!/usr/bin/env bash
# From the laptop (Git Bash), after pi/m9-deploy.sh: queue pi/m9-chain.sh on the Pi.
#
#   [STAGES="b"] pi/m9-queue.sh <start> <latest start> <stop by>
#   e.g. pi/m9-queue.sh "2026-12-23 13:50 +0530" "2026-12-23 14:30 +0530" "2026-12-23 19:35 +0530"
#
# The chain waits for the start and for a free ~/pi-lock (until the latest
# start), and ends every session, end ceilings included, by the stop-by time.
# The chain sends a session still running at the stop-by time a SIGTERM, so choose
# it a few minutes before the slot ends. The specs must be committed and unmodified. Before the first campaign the
# Pi needs a fresh boot (throttle word 0x0): the chain checks, and never reboots.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
cd "$(dirname "$0")/.."
specs=(pilot-v3 results-v3a results-v3b pilot-v3-d2048)
STAGES=${STAGES:-"pilot a b extras"}
[[ $STAGES =~ ^[a-z0-9\ ]+$ ]] || { echo "bad STAGES" >&2; exit 2; }
# Blocks C and D and the extra tests E, F and G: only when asked for, and only once frozen.
[[ " $STAGES " == *" c "* ]] && specs+=(results-v3c-d2048)
[[ " $STAGES " == *" d "* ]] && specs+=(results-v3d-d2048)
[[ " $STAGES " == *" e "* ]] && specs+=(results-v3e-fa-d2048)
[[ " $STAGES " == *" f "* ]] && specs+=(results-v3f-fa-tg128)
[[ " $STAGES " == *" g "* ]] && specs+=(results-v3g-fa-pp512)
[[ $# -eq 3 ]] || { sed -n '2,6p' "$0" >&2; exit 2; }
start=$(date -d "$1" +%s) latest=$(date -d "$2" +%s) stop=$(date -d "$3" +%s)
((start >= $(date +%s) - 60)) || { echo "$1 is in the past" >&2; exit 1; }
((latest >= start && stop > latest)) || { echo "want start <= latest < stop by" >&2; exit 1; }

refs=""
for s in "${specs[@]}"; do
  git diff --quiet HEAD -- "campaigns/$s.toml" || { echo "campaigns/$s.toml is not committed" >&2; exit 1; }
  commit=$(git log -1 --format=%H -- "campaigns/$s.toml")
  [[ -n $commit ]] || { echo "campaigns/$s.toml is not in git" >&2; exit 1; }
  # A here-string, not a pipe: with pipefail, grep -q could fail git with a SIGPIPE.
  if grep -q '^# DRAFT' <<<"$(git show "HEAD:campaigns/$s.toml")"; then
    echo "campaigns/$s.toml is still a draft; freeze it after its pilot" >&2
    exit 1
  fi
  blob=$(git show "HEAD:campaigns/$s.toml" | sha256sum | cut -d' ' -f1)
  refs+="$s:$commit:$blob "
done
if [[ ${DRY_RUN:-} == 1 ]]; then echo "m9-chain.sh $start $latest $stop <laptop_ms> <pi_ms> $refs"; exit 0; fi
# The committed blob, not the working copy (which may have CRLF line ends).
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for s in "${specs[@]}"; do git show "HEAD:campaigns/$s.toml" >"$tmp/$s.toml"; done
"${SCP[@]}" "$tmp"/*.toml "$PI:pi-infer/campaigns/"
# `;` not `&&`: otherwise the backgrounded subshell holds ssh open.
"${SSH[@]}" "cd ~ || exit 1; STAGES='$STAGES' ${NEED_C:+NEED_C=$((NEED_C))} ${NEED_D:+NEED_D=$((NEED_D))} ${NEED_E:+NEED_E=$((NEED_E))} ${NEED_F:+NEED_F=$((NEED_F))} ${NEED_G:+NEED_G=$((NEED_G))} nohup setsid pi-infer/m9v3/m9-chain.sh $start $latest $stop $(date +%s%3N) \$(awk '{printf \"%d\", \$1 * 1000}' /proc/uptime) $refs \
  >>pi-infer/logs/m9-chain.log 2>&1 </dev/null & sleep 1; tail -1 ~/pi-infer/logs/m9-chain.log"
