#!/usr/bin/env bash
# M4: where does pinfer-vs-llama.cpp disagreement come from? Every run is
# scored against one reference: llama.cpp on the same quantised file with
# f32 attention (no flash attention, f32 KV cache), so that llama.cpp's own
# f16-attention noise and pinfer's differences show up separately.
#
#   harness/m4_kld_diag.sh <size> <quant> [chunks]   e.g. 0.6b q8_0 9
set -euo pipefail

size=${1:?size}
q=${2:?quant type, e.g. q8_0}
chunks=${3:-9}
LLAMA_BIN=${LLAMA_BIN:-$HOME/pi-infer-work/src/llama.cpp-b13385/build-x86/bin}
GGUF=${GGUF:-$HOME/pi-infer-work/gguf}
WIKI=${WIKI:-$HOME/pi-infer-work/data/wikitext-2-raw/wiki.test.raw}
KLD_DIR=${KLD_DIR:-$HOME/pi-infer-work/kld}
THREADS=${THREADS:-$(nproc)}
PINFER=${PINFER:-target/release/pinfer}
out=data/raw/m4/$size/diag-$q
mkdir -p "$out" "$KLD_DIR"
m=$GGUF/qwen3-$size-$q.gguf
ref=$KLD_DIR/$size-$q-f32attn.kld

lp() { "$LLAMA_BIN/llama-perplexity" -m "$m" -c 512 --chunks "$chunks" -t "$THREADS" "$@"; }

# The reference: f32 attention.
[ -s "$ref" ] || lp -f "$WIKI" -fa off -ctk f32 -ctv f32 --kl-divergence-base "$ref" >"$out/llama-base-f32attn.log" 2>&1

# llama.cpp's own attention variants against it.
lp -fa on -ctk f16 -ctv f16 --kl-divergence-base "$ref" --kl-divergence >"$out/llama-fa-f16kv.log" 2>&1
lp -fa off -ctk f16 -ctv f16 --kl-divergence-base "$ref" --kl-divergence >"$out/llama-nofa-f16kv.log" 2>&1
lp -fa on -ctk f32 -ctv f32 --kl-divergence-base "$ref" --kl-divergence >"$out/llama-fa-f32kv.log" 2>&1 || true

# pinfer against it: quantised numerics with an f32 and an f16 cache, and
# the f32 reference numerics (dequantised weights, f32 activations).
for kv in f32 f16; do
  "$PINFER" eval kld "$m" --base "$ref" --kv "$kv" --json "$out/pinfer-quant-$kv.json" >"$out/pinfer-quant-$kv.log" 2>&1
done
"$PINFER" eval kld "$m" --base "$ref" --numerics ref --json "$out/pinfer-ref.json" >"$out/pinfer-ref.log" 2>&1
echo "done: $out"
