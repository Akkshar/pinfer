#!/usr/bin/env bash
# The M4 accuracy gates (docs/METHOD.md §6) for a build whose output bits
# differ from M4's, reusing M4's llama.cpp files and logs. Laptop only.
#
#   PINFER=<new build> OLD=<build with M4's bits> harness/fast_math_gates.sh <out dir>
#
# 1. control: OLD must reproduce M4's saved log-probabilities byte for byte,
#    or the inputs or the machine changed and nothing else here means anything;
# 2. per model: PINFER against F16 and against llama.cpp on the same file (N = 9),
#    then llama-perplexity scoring llama.cpp against PINFER's saved file;
# 3. per model, one chunk: the one-token path with all fusions and the batch path
#    on 1 and 4 threads must give the bytes of step 2;
# 4. 1.7B at N = 40 against M8's F16 base.
# A stopped run resumes: a model or an N = 40 run that is done has a .ok file.
# <out>/gates.md is written by harness/m4_gates.py from these logs and M4's.
set -uo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:?output directory}")
PINFER=${PINFER:?} OLD=${OLD:?}
B=$HOME/pi-infer-work
LLAMA_BIN=${LLAMA_BIN:-$B/src/llama.cpp-b13385/build-x86/bin}
WIKI=$B/data/wikitext-2-raw/wiki.test.raw
KLD=$B/kld THREADS=${THREADS:-8} T=${TMP_KLD:-$B/kld-fast}
mkdir -p "$out" "$T"
bad=0
fail() { echo "FAIL $*"; bad=1; }
kld() { local bin=$1 m=$2; shift 2; nice -n 15 "$bin" eval kld "$B/gguf/qwen3-$m.gguf" -t "$THREADS" "$@"; }
same() { python3 harness/kld_cmp.py "$1" "$2" --chunks "$3"; }
{
  date -u +%FT%TZ
  sha256sum "$PINFER" "$OLD"
  echo "threads $THREADS; $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
} >>"$out/env.txt"

m=0.6b-q8_0
kld "$OLD" $m --base "$KLD/0.6b-f16.kld" --chunks 1 --save-logits "$T/c.kld" >"$out/control-$m.log" 2>&1 || fail "control run"
r=$(same "$T/c.kld" "$KLD/$m-pinfer.kld" 1) && echo "control $m: $r" || { echo "control $m: $r"; echo "STOP: the control differs"; exit 3; }

for size in 0.6b 1.7b; do
  mkdir -p "$out/$size"
  cp -r data/raw/m4/$size/llama-base-*.log data/raw/m4/$size/llama-q?_0-vs-f16.log data/raw/m4/$size/floor-q?_0 "$out/$size/"
  for q in q8_0 q4_0; do
    m=$size-$q o=$out/$size t0=$SECONDS bad0=$bad
    [ ! -e "$o/$q.ok" ] || { echo "$m: done before"; continue; }
    kld "$PINFER" $m --base "$KLD/$size-f16.kld" --check-tokens "$WIKI" --save-logits "$T/$m.kld" --json "$o/pinfer-$q-vs-f16.json" >"$o/pinfer-$q-vs-f16.log" 2>&1 || fail "$m vs f16"
    kld "$PINFER" $m --base "$KLD/$m.kld" --json "$o/pinfer-$q-vs-llama-$q.json" >"$o/pinfer-$q-vs-llama-$q.log" 2>&1 || fail "$m vs llama"
    nice -n 15 "$LLAMA_BIN/llama-perplexity" -c 512 --chunks 9 -fa on -ctk f16 -ctv f16 -t "$THREADS" -m "$B/gguf/qwen3-$m.gguf" \
      --kl-divergence-base "$T/$m.kld" --kl-divergence >"$o/llama-$q-vs-pinfer-$q.log" 2>&1 || fail "$m cross-check"
    for v in "step|--stepwise --fuse all" "t1|--threads 1" "t4|--threads 4"; do
      f=$T/v.kld
      # shellcheck disable=SC2086
      nice -n 15 "$PINFER" eval kld "$B/gguf/qwen3-$m.gguf" --base "$KLD/$size-f16.kld" --chunks 1 --save-logits "$f" ${v#*|} >"$out/v.log" 2>&1 || fail "$m ${v%%|*}"
      r=$(same "$f" "$T/$m.kld" 1) || fail "$m ${v%%|*} differs"
      echo "$m ${v%%|*}: $r"
    done
    rm -f "$T/$m.kld"
    [ "$bad" != "$bad0" ] || touch "$o/$q.ok"
    echo "$m done, $((SECONDS - t0)) s"
  done
done
rm -f "$out/v.log"
# m4_gates.py exits 0 whatever the verdict, so the verdict is read from its file.
python3 harness/m4_gates.py "$out" && grep -q '"all_pass": true' "$out/gates.json" || fail gates
for q in q8_0 q4_0; do
  [ -e "$out/n40-$q.ok" ] || kld "$PINFER" 1.7b-$q --base "$B/kld-n40/1.7b-f16.kld" --chunks 40 --json "$out/n40-$q-vs-f16.json" >"$out/n40-$q-vs-f16.log" 2>&1 && touch "$out/n40-$q.ok" || fail "n40 $q"
  echo "n40 $q: $(grep -E 'Mean +KLD|Mean PPL\(Q\)|Same top' "$out/n40-$q-vs-f16.log" | tr -s ' ' | tr '\n' ';')"
done
rm -rf "$T"
echo "ENDED $(date -u +%FT%TZ) bad=$bad"
exit $bad
