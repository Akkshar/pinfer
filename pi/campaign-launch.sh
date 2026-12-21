#!/usr/bin/env bash
# Start a pinfer-lab campaign session (or the PMU calibration) on the Pi,
# detached, from the laptop (Git Bash or WSL). PLAN.md §4, §7.3.
#
#   pi/campaign-launch.sh run <campaigns/x.toml> [--not-before <date>] [-- <extra runner flags>]
#   pi/campaign-launch.sh calibrate [--not-before <date>]
#
# What it does:
#   1. builds pinfer-lab, membw and peakops for aarch64 (skip with NO_BUILD=1);
#   2. records the spec's git state: last commit touching it, whether the
#      working copy differs from HEAD, and the sha256 of the committed blob.
#      The runner refuses a non-pilot spec that is uncommitted or modified;
#   3. copies the binaries to ~/pi-infer/bin and the spec to ~/pi-infer/campaigns;
#   4. starts the runner with nohup + setsid, passing the laptop's UTC time
#      (the Pi clock is wrong; the runner records the offset). --not-before
#      takes anything `date -d` reads, e.g. "2026-12-20 09:00 +0530"; the
#      runner sleeps until then before taking the lock.
# The runner itself takes ~/pi-lock and pinfer-benchmode (on, and off on exit).
# Follow with:  ssh <pi> tail -f ~/pi-infer/logs/<log printed below>
set -euo pipefail

PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=aarch64-unknown-linux-musl

mode=${1:-}; shift || true
spec=""
if [[ $mode == run ]]; then
  spec=${1:?usage: campaign-launch.sh run <spec.toml> [--not-before <date>] [-- extra]}; shift
elif [[ $mode != calibrate ]]; then
  sed -n '2,8p' "$0"; exit 2
fi
not_before=""
extra=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --not-before) not_before=$(date -u -d "$2" +%s%3N); shift 2 ;;
    --) shift; extra=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
if [[ -z ${NO_BUILD:-} ]]; then
  cargo build --release --locked --target "$T" -p pinfer-lab -p membw -p peakops
fi
"${SSH[@]}" 'mkdir -p ~/pi-infer/bin ~/pi-infer/campaigns ~/pi-infer/logs ~/pi-infer/runs'
"${SCP[@]}" target/$T/release/{pinfer-lab,pinfer-measure,membw,peakops} "$PI:pi-infer/bin/"

args=()
if [[ $mode == run ]]; then
  rel=$(git ls-files --full-name --error-unmatch "$spec" 2>/dev/null || true)
  name=$(basename "$spec" .toml)
  if [[ -n $rel ]]; then
    commit=$(git log -1 --format=%H -- "$spec")
    blob=$(git show "HEAD:$rel" | sha256sum | cut -d' ' -f1)
    args+=(--spec-git "$commit" --spec-blob-sha256 "$blob")
    if ! git diff --quiet HEAD -- "$spec"; then args+=(--spec-dirty); fi
  else
    args+=(--spec-dirty)
  fi
  "${SCP[@]}" "$spec" "$PI:pi-infer/campaigns/$name.toml"
  cmd=(pi-infer/bin/pinfer-lab campaign run "pi-infer/campaigns/$name.toml")
  label=$name
else
  cmd=(pi-infer/bin/pinfer-lab pmu-calibrate --membw pi-infer/bin/membw)
  label=pmu-calibrate
fi

laptop_ms=$(date -u +%s%3N)
args+=(--laptop-utc "$laptop_ms")
[[ -n $not_before ]] && args+=(--not-before "$not_before")
log="pi-infer/logs/$label-$(date -u +%Y%m%dT%H%M%SZ).log"
# Paths are relative to the Pi home directory (ssh starts there).
# `;` not `&&`: with `&&` the `&` backgrounds the whole list in a subshell that
# keeps ssh's stdout open, so ssh would not return until the runner exits.
remote="cd ~ || exit 1; nohup setsid ${cmd[*]} ${args[*]} ${extra[*]:-} > $log 2>&1 < /dev/null & echo started pid \$!"
"${SSH[@]}" "$remote"
echo "laptop UTC $(date -u -d @"${laptop_ms:0:10}" +%FT%TZ); log: ~/$log"
