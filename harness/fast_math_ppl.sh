#!/usr/bin/env bash
# Full-text perplexity of the fast-math engine on the laptop (METHOD.md 6.4's
# text, chunks and scoring), Qwen3-1.7B Q8_0 then Q4_0. A stopped run resumes.
# M8's per-chunk results for the old engine and llama.cpp are the baselines:
# the old engine on this machine must first reproduce them digit for digit.
#
#   fast_math_ppl.sh <old pinfer> <new pinfer> <dir with the 1.7B files> \
#                    <wiki.test.raw> <dir with m8-ppl-{q8_0,q4_0}.tsv> <out dir>
set -euo pipefail
old=$1 new=$2 gguf=$3 text=$4 m8=$5 out=$6; T=${THREADS:-8}
mkdir -p "$out"; cd "$out"
exec 9>run.lock; flock -n 9 || { echo "already running"; exit 1; }
rows() { grep -v '^#' "$1" | tail -n +2 | cut -f1-4; }
ppl() { nice -n 19 "$1" eval ppl --text "$text" --out "$2" --threads "$T" "${@:4}" "$gguf/qwen3-1.7b-$3.gguf"; }
{ date -u +%FT%TZ; sha256sum "$old" "$new"; echo "threads $T"; } >>env.txt
for q in ${QUANTS:-q8_0 q4_0}; do
  if [ ! -e "control-$q.ok" ]; then
    rm -f "control-$q.tsv"; ppl "$old" "control-$q.tsv" "$q" --chunks 2 >"control-$q.log" 2>&1
    cmp <(rows "control-$q.tsv") <(rows "$m8/m8-ppl-$q.tsv" | head -2) || { echo "CONTROL FAILED $q"; exit 1; }
    touch "control-$q.ok"; echo "control $q: old engine = M8's Pi rows, digit for digit"
  fi
  echo "$q start $(date -u +%FT%TZ)"; ppl "$new" "ppl-$q.tsv" "$q" >>"ppl-$q.log" 2>&1
  echo "$q done $(date -u +%FT%TZ), $(rows "ppl-$q.tsv" | wc -l) chunks"
done
