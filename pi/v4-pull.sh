#!/usr/bin/env bash
# From the laptop (Git Bash), once a v4 chain has ended: copy campaign v4p's (or v4g's) runs into data/raw/ and
# the chain's logs (kernel-line counts, output check) into data/raw/v4p-logs/ (or v4g-logs/), and compare every file's sha256 with the Pi's
# copy. It changes nothing on the Pi, and refuses while a chain runs or waits, because copying would disturb it.
# The Pi's env-snapshot records the kernel command line with the board's hardware address: masked in the copies, after
# the comparison, because this repository may become public. So those files' sha256 differ from the Pi's.
#
#   pi/v4-pull.sh                Next: harness/analysis/v4_prompt.py (after day 2)
#   CAMPAIGN=v4g pi/v4-pull.sh   the same for v4g; next: harness/analysis/v4_generation.py
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
O=(-o HostKeyAlias=172.16.99.10 -o ConnectTimeout=10)
cd "$(dirname "$0")/.."
RAW=${RAW:-data/raw}
C=${CAMPAIGN:-v4p}
case $C in
v4p) log=v4-chain.log names="pilot-v4p results-v4p-day1 results-v4p-day2" ;;
v4g) log=v4g-chain.log names="pilot-v4g results-v4g-day1-tg128 results-v4g-day1-d2048 results-v4g-day2-tg128 results-v4g-day2-d2048" ;;
*) echo "unknown campaign: $C" >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ssh "${O[@]}" "$PI" "bash -s -- $C $log $names" >"$tmp/state" <<'REMOTE'
cd ~/pi-infer || exit 1
C=$1 log=$2
shift 2
if pgrep -f '[v]4-chain\.sh' >/dev/null || pgrep -x pinfer-lab >/dev/null; then echo RUNNING; exit 0; fi
echo "throttled $(vcgencmd get_throttled)"
have=()
for n in "$@"; do if [ -s "runs/$n/runs.jsonl" ]; then have+=("runs/$n"); else echo "missing $n"; fi; done
# The logs that the chain names.
mapfile -t logs < <(grep -oE "pi-infer/logs/(v4-check-(tests|same|fused)|(pilot|results)-$C[a-z0-9-]*)-[0-9TZ]+\.log" "logs/$log" | sed 's,^pi-infer/,,' | sort -u)
find "${have[@]}" "logs/$log" "${logs[@]}" -type f -exec sha256sum {} +
REMOTE
grep -q '^RUNNING' "$tmp/state" && { echo "a campaign is still running or waiting on the Pi; nothing was copied" >&2; exit 1; }
grep -E '^(throttled|missing)' "$tmp/state" || true
grep -E '^[0-9a-f]{64} [ *]' "$tmp/state" >"$tmp/sums" || { echo "the Pi listed no files" >&2; exit 1; }
cut -c67- "$tmp/sums" >"$tmp/files"
mkdir -p "$tmp/new"
ssh "${O[@]}" "$PI" 'tar -C pi-infer -cf - -T -' <"$tmp/files" | tar -C "$tmp/new" -xf -
(cd "$tmp/new" && sha256sum --quiet -c "$tmp/sums") || { echo "a copy differs from the Pi's file; nothing was kept" >&2; exit 1; }
mac='([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}'
mapfile -d '' -t masked < <(grep -rlZE "macaddr=$mac" "$tmp/new" || true)
((${#masked[@]} == 0)) || sed -b -i -E "s/(macaddr=)$mac/\\1xx:xx:xx:xx:xx:xx/g" "${masked[@]}"
if grep -rqE "(^|[^0-9A-Fa-f:])$mac([^0-9A-Fa-f:]|\$)" "$tmp/new"; then echo "a hardware address is left in: $(grep -rlE "$mac" "$tmp/new" | sed "s,^$tmp/new/,," | tr '\n' ' '); nothing was kept" >&2; exit 1; fi
mkdir -p "$RAW/$C-logs"
[[ -d $tmp/new/runs ]] && cp -r "$tmp/new/runs/." "$RAW/"
cp "$tmp"/new/logs/* "$RAW/$C-logs/"
echo "copied and checked $(wc -l <"$tmp/sums") files into $RAW; hardware address masked in ${#masked[@]}"
