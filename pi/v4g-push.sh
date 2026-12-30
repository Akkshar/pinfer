#!/usr/bin/env bash
# Copy campaign v4g's scripts to ~/pi-infer/v4g (docs/campaign-v4g.md). No binaries: v4g measures the two pinfer builds
# that are already there, m9v3's and m9v4's, and stops here if either isn't the file that campaign v4p measured.
# Run from Git Bash on the laptop, inside the booked window. Copying only; it starts nothing.
#
#   pi/v4g-push.sh     Next: CAMPAIGN=v4g STAGES="check pilot day1" pi/v4-queue.sh ...
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 -o ConnectTimeout=10 "$PI")
cd "$(dirname "$0")/.."
files=(pi/v4-chain.sh pi/v4-check.sh pi/m9-fused-check.sh campaigns/prompts-v4g.json docs/writeup-1.md)
git diff --quiet HEAD -- "${files[@]}" || { echo "commit the scripts first" >&2; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
for f in "${files[@]}"; do git show "HEAD:$f" >"$stage/$(basename "$f")"; done
mv "$stage/writeup-1.md" "$stage/long.txt" # any long text will do for the check after a long prompt
git rev-parse HEAD >"$stage/COMMIT"
# What v4p's first day recorded about both pinfer builds: "<sha256>  <path under ~/pi-infer>".
want=$(git show HEAD:data/raw/results-v4p-day1/manifest.json | awk -F'"' '
  $2 ~ /^pinfer-v[34]$/ { d = "m9" substr($2, 8) } /}/ { d = "" }
  d && $2 ~ /^pinfer-musl(-bench)?$/ { print $4 "  " d "/" $2 }' | sort -u)
[[ $(wc -l <<<"$want") == 4 ]] || { echo "campaign v4p's manifest doesn't name both builds" >&2; exit 1; }
"${SSH[@]}" 'set -e; mkdir -p ~/pi-infer/v4g; ~/pi-infer/bin/pi-lock acquire pi-infer "copying campaign v4g"
  flock -n ~/pi-infer/m9v4/chain.lock true || { ~/pi-infer/bin/pi-lock release pi-infer; exit 1; }' ||
  { echo "the Pi is in use, or a chain is waiting there; nothing was copied" >&2; exit 1; }
trap '"${SSH[@]}" "~/pi-infer/bin/pi-lock release pi-infer"; rm -rf "$stage"' EXIT
"${SSH[@]}" 'cd ~/pi-infer && sha256sum --quiet -c -' <<<"$want" || { echo "a pinfer build on the Pi isn't the one campaign v4p measured; nothing was copied" >&2; exit 1; }
tar -C "$stage" -cf - . | "${SSH[@]}" 'tar -C ~/pi-infer/v4g -xf - && chmod +x ~/pi-infer/v4g/*.sh'
(cd "$stage" && sha256sum -- * | sed 's/ \*/  /') | "${SSH[@]}" 'cd ~/pi-infer/v4g && sha256sum --quiet -c -' || { echo "a copy on the Pi differs" >&2; exit 1; }
echo "copied and compared $(ls "$stage" | wc -l) files, commit $(cat "$stage/COMMIT"); both pinfer builds are campaign v4p's"
