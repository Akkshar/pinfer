#!/usr/bin/env bash
# M6: the decode fast path and its fusions must reproduce M5's log-probabilities
# byte for byte (the M4 accuracy gates, via the M4 saved-logit files).
#
#   harness/m6_verify.sh [cases...]     cases: 0.6b-q8_0:2 0.6b-q4_0:1 1.7b-q8_0:1 1.7b-q4_0:1  ("size-quant:chunks")
#
# For every case and every variant (batch with the general pass, the decode
# path stepwise with each fusion setting, and the stepwise general pass) it
# scores N chunks, saves pinfer's log-probabilities and compares their record
# bytes with ~/pi-infer-work/kld/<size>-<quant>-pinfer.kld (M4/M5's file).
# Needs the same inputs as harness/m4_kld.sh and a release build.
set -uo pipefail
PINFER=${PINFER:-target/release/pinfer}
GGUF=${GGUF:-$HOME/pi-infer-work/gguf}
KLD_DIR=${KLD_DIR:-$HOME/pi-infer-work/kld}
WIKI=${WIKI:-$HOME/pi-infer-work/data/wikitext-2-raw/wiki.test.raw}
OUT=${OUT:-/tmp/m6-verify}
mkdir -p "$OUT"
cases=("$@")
((${#cases[@]})) || cases=(0.6b-q8_0:2 0.6b-q4_0:1 1.7b-q8_0:1 1.7b-q4_0:1)
# name | extra flags
variants=(
  "batch|"
  "step-none|--stepwise --fuse none"
  "step-all|--stepwise --fuse all"
  "step-nofast|--stepwise --no-fast"
)
rc=0
for c in "${cases[@]}"; do
  sq=${c%%:*} n=${c##*:} size=${sq%%-*} q=${sq#*-}
  for v in "${variants[@]}"; do
    name=${v%%|*} flags=${v#*|}
    f=$OUT/$sq-$name.kld
    # shellcheck disable=SC2086
    "$PINFER" eval kld "$GGUF/qwen3-$size-$q.gguf" --base "$KLD_DIR/$size-f16.kld" --chunks "$n" \
      --save-logits "$f" $flags >"$OUT/$sq-$name.log" 2>&1 || { echo "$sq $name: RUN FAILED"; rc=1; continue; }
    res=$(python3 "$(dirname "$0")/kld_cmp.py" "$f" "$KLD_DIR/$sq-pinfer.kld" --chunks "$n") || rc=1
    echo "$sq $name: $res | $(grep -m1 'Mean    KLD' "$OUT/$sq-$name.log" | tr -s ' ')"
    rm -f "$f"
  done
done
exit $rc
