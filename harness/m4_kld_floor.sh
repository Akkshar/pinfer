#!/usr/bin/env bash
# M4: the noise floor of "same file, slightly different arithmetic". Each
# engine is compared with itself after one small change, so the result says
# how far two correct implementations can drift apart on these tokens.
#
#   harness/m4_kld_floor.sh <size> <quant> [chunks]   e.g. 0.6b q8_0 9
#
# Needs the bases m4_kld.sh made ($KLD_DIR/<size>-f16.kld and
# $KLD_DIR/<size>-<quant>.kld, the latter llama.cpp with flash attention and
# an f16 KV cache).
set -euo pipefail

size=${1:?size}
q=${2:?quant type}
chunks=${3:-9}
LLAMA_BIN=${LLAMA_BIN:-$HOME/pi-infer-work/src/llama.cpp-b13385/build-x86/bin}
GGUF=${GGUF:-$HOME/pi-infer-work/gguf}
KLD_DIR=${KLD_DIR:-$HOME/pi-infer-work/kld}
THREADS=${THREADS:-$(nproc)}
PINFER=${PINFER:-target/release/pinfer}
NUMERICS=${NUMERICS-quant ref}   # pinfer numerics to test (ref is slower; empty: llama.cpp only)
out=data/raw/m4/$size/floor-$q
mkdir -p "$out"
m=$GGUF/qwen3-$size-$q.gguf
f16=$KLD_DIR/$size-f16.kld
lbase=$KLD_DIR/$size-$q.kld

# pinfer with itself: the KV cache type is the only change. With quantised
# numerics (Q8_0 activations) and with the f32 reference numerics.
for n in $NUMERICS; do
  a=$KLD_DIR/$size-$q-pinfer-$n-f32kv.kld
  [ -s "$a" ] || "$PINFER" eval kld "$m" --base "$f16" --numerics "$n" --kv f32 --save-logits "$a" \
    --json "$out/pinfer-$n-f32kv-vs-f16.json" >"$out/pinfer-$n-f32kv-vs-f16.log" 2>&1
  "$PINFER" eval kld "$m" --base "$a" --numerics "$n" --kv f16 \
    --json "$out/pinfer-$n-f16kv-vs-pinfer-$n-f32kv.json" >"$out/pinfer-$n-f16kv-vs-pinfer-$n-f32kv.log" 2>&1
done

# llama.cpp with itself: flash attention off instead of on (f16 KV both),
# and a different thread count.
lp() { "$LLAMA_BIN/llama-perplexity" -m "$m" -c 512 --chunks "$chunks" "$@"; }
lp -t "$THREADS" -fa off -ctk f16 -ctv f16 --kl-divergence-base "$lbase" --kl-divergence >"$out/llama-nofa-vs-llama-fa.log" 2>&1
lp -t 6 -fa on -ctk f16 -ctv f16 --kl-divergence-base "$lbase" --kl-divergence >"$out/llama-fa-t6-vs-llama-fa.log" 2>&1
echo "done: $out"
