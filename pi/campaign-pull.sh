#!/usr/bin/env bash
# Copy a campaign's raw data from the Pi into data/raw/<campaign>/ (PLAN.md §4).
#
#   pi/campaign-pull.sh <campaign name>      e.g. pilot-m1-rtv2, pmu-calib-20261220T040000Z
#
# Copies ~/pi-infer/runs/<name>/ as is (manifest.json, runs.jsonl, thermal/,
# env/, logs/, ceilings/ or calib.jsonl). Files already here are overwritten
# by the Pi's copy; nothing on the Pi is changed.
set -euo pipefail

PI=${PI:-akksh@172.16.99.10}
name=${1:?usage: campaign-pull.sh <campaign name>}
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad name: $name" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/data/raw"
scp -q -r -o HostKeyAlias=172.16.99.10 "$PI:pi-infer/runs/$name" "$ROOT/data/raw/"
echo "pulled to data/raw/$name: $(find "$ROOT/data/raw/$name" -type f | wc -l) files, $(du -sh "$ROOT/data/raw/$name" | cut -f1)"
