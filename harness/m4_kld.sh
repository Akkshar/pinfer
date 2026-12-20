#!/usr/bin/env bash
# M4 KL-divergence campaign (PLAN.md §4.6, docs/METHOD.md v2): llama.cpp
# b13385 and pinfer scored on the same wikitext-2 tokens.
#
#   harness/m4_kld.sh <size> [chunks]      e.g. harness/m4_kld.sh 0.6b 9
#
# Needs: the x86 llama.cpp build ($LLAMA_BIN), the GGUFs ($GGUF), wikitext-2
# test text ($WIKI), a release pinfer build (target/release/pinfer). Large
# .kld files go to $KLD_DIR (not in git); the text logs and JSON summaries
# go to data/raw/m4/<size>/.
set -euo pipefail

size=${1:?size, e.g. 0.6b}
chunks=${2:-9}
LLAMA_BIN=${LLAMA_BIN:-$HOME/pi-infer-work/src/llama.cpp-b13385/build-x86/bin}
GGUF=${GGUF:-$HOME/pi-infer-work/gguf}
WIKI=${WIKI:-$HOME/pi-infer-work/data/wikitext-2-raw/wiki.test.raw}
KLD_DIR=${KLD_DIR:-$HOME/pi-infer-work/kld}
THREADS=${THREADS:-$(nproc)}
PINFER=${PINFER:-target/release/pinfer}
out=data/raw/m4/$size
mkdir -p "$out" "$KLD_DIR"

# llama-perplexity settings of every run: 512-token chunks (255 scored
# tokens each), flash attention with an f16 KV cache (pinfer's quantised
# numerics also keep K/V in f16).
lp() { "$LLAMA_BIN/llama-perplexity" -c 512 --chunks "$chunks" -fa on -ctk f16 -ctv f16 -t "$THREADS" "$@"; }

{
  echo "date: $(date -u +%FT%TZ)"
  echo "host: $(uname -srm); $(nproc) threads; $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "llama.cpp: $("$LLAMA_BIN/llama-cli" --version 2>&1 | grep -m1 version || true)"
  echo "pinfer: $("$PINFER" 2>&1)"
  echo "wiki: $(sha256sum "$WIKI" | cut -c1-16) $(wc -c <"$WIKI") bytes"
  for q in f16 q8_0 q4_0; do
    echo "gguf $q: $(sha256sum "$GGUF/qwen3-$size-$q.gguf" | cut -c1-16)"
  done
  echo "chunks: $chunks x 512 (255 scored per chunk); threads $THREADS"
} >"$out/env.txt"

# 1. Bases: the F16 model's log-probabilities, and llama.cpp Q8_0's (the
#    reference for "pinfer vs llama.cpp on the same file").
for q in f16 q8_0 q4_0; do
  [ -s "$KLD_DIR/$size-$q.kld" ] ||
    lp -m "$GGUF/qwen3-$size-$q.gguf" -f "$WIKI" --kl-divergence-base "$KLD_DIR/$size-$q.kld" \
      >"$out/llama-base-$q.log" 2>&1
done

# 2. llama.cpp quantised models vs the F16 base.
for q in q8_0 q4_0; do
  lp -m "$GGUF/qwen3-$size-$q.gguf" --kl-divergence-base "$KLD_DIR/$size-f16.kld" --kl-divergence \
    >"$out/llama-$q-vs-f16.log" 2>&1
done

# 3. pinfer (quantised numerics) vs the F16 base and vs llama.cpp on the
#    same file. The first run also checks pinfer's tokens against
#    llama.cpp's and saves pinfer's log-probabilities for step 4.
for q in q8_0 q4_0; do
  "$PINFER" eval kld "$GGUF/qwen3-$size-$q.gguf" --base "$KLD_DIR/$size-f16.kld" \
    --check-tokens "$WIKI" --save-logits "$KLD_DIR/$size-$q-pinfer.kld" \
    --json "$out/pinfer-$q-vs-f16.json" >"$out/pinfer-$q-vs-f16.log" 2>&1
  "$PINFER" eval kld "$GGUF/qwen3-$size-$q.gguf" --base "$KLD_DIR/$size-$q.kld" \
    --json "$out/pinfer-$q-vs-llama-$q.json" >"$out/pinfer-$q-vs-llama-$q.log" 2>&1
done

# 4. Cross-check: llama-perplexity scores llama.cpp against pinfer's saved
#    log-probabilities (its reader and statistics on pinfer's writer).
for q in q8_0 q4_0; do
  lp -m "$GGUF/qwen3-$size-$q.gguf" --kl-divergence-base "$KLD_DIR/$size-$q-pinfer.kld" --kl-divergence \
    >"$out/llama-$q-vs-pinfer-$q.log" 2>&1
done
echo "done: $out"
