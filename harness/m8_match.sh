#!/usr/bin/env bash
# M8: prove `pinfer eval ppl` scores the same tokens the same way as
# llama-perplexity, on a few chunks (docs/METHOD.md §6.4).
#
#   harness/m8_match.sh <size> <quant> [chunks=8]     e.g. 0.6b q8_0
#
# Both engines run on the first chunks of wikitext-2 with the same GGUF.
# harness/analysis/m8_quality.py match compares the outputs chunk by chunk.
set -euo pipefail
size=${1:?size} q=${2:?quant} n=${3:-8}
LLAMA_BIN=${LLAMA_BIN:-$HOME/pi-infer-work/src/llama.cpp-b13385/build-x86/bin}
GGUF=${GGUF:-$HOME/pi-infer-work/gguf}
WIKI=${WIKI:-$HOME/pi-infer-work/data/wikitext-2-raw/wiki.test.raw}
PINFER=${PINFER:-target/release/pinfer}
THREADS=${THREADS:-10}
out=${OUT:-data/raw/m8/match}
mkdir -p "$out"
m=$GGUF/qwen3-$size-$q.gguf
"$LLAMA_BIN/llama-perplexity" -m "$m" -f "$WIKI" -c 512 --chunks "$n" -fa on -ctk f16 -ctv f16 \
  -t "$THREADS" --ppl-output-type 1 >"$out/$size-$q-llama.log" 2>&1
"$PINFER" eval ppl "$m" --text "$WIKI" --out "$out/$size-$q-pinfer.tsv" --chunks "$n" -t "$THREADS" \
  --no-pin >"$out/$size-$q-pinfer.log" 2>&1
tail -1 "$out/$size-$q-pinfer.log"
grep "Final estimate" "$out/$size-$q-llama.log"
