#!/usr/bin/env bash
# From the laptop (Git Bash), once the M9 chain has ended: copy its campaigns, the chain log and the extras logs
# into data/raw/, and compare every file's sha256 with the Pi's copy. It changes nothing on the Pi.
#
#   pi/m9-pull.sh [campaign]...     default: every campaign of METHOD.md §11 that the Pi has
#
# It refuses while a chain is running or waiting, because copying would disturb the measurements.
# Next: harness/m9_results.py.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
O=(-o HostKeyAlias=172.16.99.10 -o ConnectTimeout=10)
cd "$(dirname "$0")/.."
RAW=${RAW:-data/raw}
names=("$@")
[[ $# -gt 0 ]] || names=(pilot-v3 results-v3a results-v3b pilot-v3-d2048 results-v3d-d2048 results-v3c-d2048 results-v3e-fa-d2048 results-v3f-fa-tg128 results-v3g-fa-pp512)
for n in "${names[@]}"; do [[ $n =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad name: $n" >&2; exit 2; }; done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# One connection: is a chain alive, what is there, and the sums of all of it.
ssh "${O[@]}" "$PI" 'bash -s' -- "${names[@]}" >"$tmp/state" <<'REMOTE'
cd ~/pi-infer || exit 1
if pgrep -f '[m]9-chain\.sh' >/dev/null || pgrep -x pinfer-lab >/dev/null; then echo RUNNING; exit 0; fi
echo "throttled $(vcgencmd get_throttled)"
have=()
for n in "$@"; do if [ -s "runs/$n/runs.jsonl" ]; then have+=("runs/$n"); else echo "missing $n"; fi; done
# The extras logs that the chain names; the pilot's and the blocks' runner logs hold nothing that runs.jsonl lacks.
mapfile -t logs < <(grep -oE 'pi-infer/logs/m9-extras-(check|prof|load)-[0-9TZ]+\.log' logs/m9-chain.log | sed 's,^pi-infer/,,' | sort -u)
find "${have[@]}" logs/m9-chain.log "${logs[@]}" -type f -exec sha256sum {} +
REMOTE
grep -q '^RUNNING' "$tmp/state" && { echo "a campaign is still running or waiting on the Pi; nothing was copied" >&2; exit 1; }
grep -E '^(throttled|missing)' "$tmp/state" || true
grep -E '^[0-9a-f]{64} [ *]' "$tmp/state" >"$tmp/sums" || { echo "the Pi listed no files" >&2; exit 1; }

cut -c67- "$tmp/sums" >"$tmp/files"
mkdir -p "$tmp/new"
ssh "${O[@]}" "$PI" 'tar -C pi-infer -cf - -T -' <"$tmp/files" | tar -C "$tmp/new" -xf -
(cd "$tmp/new" && sha256sum --quiet -c "$tmp/sums") || { echo "a copy differs from the Pi's file; nothing was kept" >&2; exit 1; }
mkdir -p "$RAW/m9v3-extras"
[[ -d $tmp/new/runs ]] && cp -r "$tmp/new/runs/." "$RAW/"
for f in "$tmp"/new/logs/*; do
  # The chain log also names v1's and v2's extras; those are in the repository already.
  [[ $f != */m9-chain.log && (-e $RAW/m9-extras/${f##*/} || -e $RAW/m9v2-extras/${f##*/}) ]] || cp "$f" "$RAW/m9v3-extras/"
done
echo "copied and checked $(wc -l <"$tmp/sums") files into $RAW ($(cut -d/ -f2 <(grep '^runs/' "$tmp/files") | sort -u | tr '\n' ' ')+ m9v3-extras)"
