#!/usr/bin/env bash
# M8 quality campaign on the Pi, one quant type (docs/METHOD.md section 6, N = 40 and the full file).
# Started by pi/m8-chain.sh under the pi-lock; never by hand without it.
#
#   m8-block.sh <q8_0|q4_0> <deadline_epoch_s>
#
# Steps, each skipped if an earlier start finished it:
#   check      sha256 of every input and binary against m8/SHA256SUMS
#   threads    llama.cpp gives the same per-chunk NLL at T=3 and T=4 (4 chunks)
#   kld        5 runs at N = 40
#   ppl        the whole of wikitext-2, pinfer then llama.cpp
# pinfer's perplexity resumes chunk by chunk; the others start again.
# Every step is cut off at the deadline. Results: ~/pi-infer/runs/m8-quality/<quant>/.
set -uo pipefail
q=${1:?quant} deadline=${2:?deadline}
case $q in q8_0) LT=3 ;; q4_0) LT=4 ;; *) echo "bad quant $q" >&2; exit 2 ;; esac # llama.cpp's fastest T
cd ~/pi-infer || exit 1
B=$HOME/pi-infer
m=$B/models/qwen3-1.7b-$q.gguf
f16=$B/m8/data/1.7b-f16.kld own=$B/m8/data/1.7b-$q.kld
wiki=$B/m8/data/wiki.test.raw
P=$B/m8/pinfer-musl
L=$B/llama.cpp/build-default/bin/llama-perplexity
out=$B/runs/m8-quality/$q
mkdir -p "$out"
export OMP_PROC_BIND=close OMP_PLACES=cores
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$out/block.log"; }

sampler=
cleanup() {
  [[ -n $sampler ]] && kill "$sampler" 2>/dev/null
  sudo -n /usr/local/sbin/pinfer-benchmode off >>"$out/block.log" 2>&1
  say "block end"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
say "block $q start, deadline $(date -u -d "@$deadline" +%FT%TZ), pinfer $(cat m8/COMMIT), kernel $(uname -r)"
sudo -n /usr/local/sbin/pinfer-benchmode on >>"$out/block.log" 2>&1 || { say "benchmode failed"; exit 1; }
(
  echo "# epoch_s temp_c throttled arm_clock_hz"
  while :; do
    t=$(vcgencmd measure_temp) c=$(vcgencmd measure_clock arm) h=$(vcgencmd get_throttled)
    t=${t#temp=}
    echo "$(date +%s) ${t%\'C} ${h#throttled=} ${c#*=}"
    sleep 5
  done
) >"$out/health-$(date -u +%Y%m%dT%H%M%SZ).txt" &
sampler=$!

# step <name> <done pattern> <file it must be in> <command...>: skip if done, stop the block if it fails.
step() {
  local n=$1 pat=$2 f=$3 left t0 rc
  shift 3
  grep -qs -- "$pat" "$f" && { say "$n: already done"; return; }
  left=$((deadline - $(date +%s)))
  ((left > 60)) || { say "$n: no time left"; exit 3; }
  t0=$(date +%s)
  timeout "$left" "$@"
  rc=$?
  say "$n: rc=$rc, $(($(date +%s) - t0)) s"
  ((rc == 0)) && grep -qs -- "$pat" "$f" || { say "$n: FAILED"; exit 1; }
}
to() { local f=$1; shift; "$@" >"$f" 2>&1; }
export -f to
lp() { # lp <log> <args...>
  local f=$1; shift
  bash -c 'to "$@"' _ "$f" "$L" -m "$m" -c 512 -ctk f16 -ctv f16 "$@"
}
export -f lp; export L m
llama() { local n=$1 pat=$2 f=$3; shift 3; step "$n" "$pat" "$f" bash -c 'lp "$@"' _ "$f" "$@"; }
pf() { local n=$1 pat=$2 f=$3; shift 3; step "$n" "$pat" "$f" bash -c 'to "$@"' _ "$f" "$P" "$@"; }

to_check() { grep -E " (m8/|models/qwen3-1.7b-$1|llama.cpp/)" m8/SHA256SUMS | sha256sum -c --quiet && echo "inputs OK"; }
export -f to_check
step check "inputs OK" "$out/check.log" bash -c 'to_check "$1" >"$2" 2>&1' _ "$q" "$out/check.log"

FIN="Final estimate: PPL" STAT="Same top p"
for t in 3 4; do
  llama "threads-$t" "$FIN" "$out/llama-4chunks-t$t.log" -f "$wiki" --chunks 4 -fa on -t "$t" --ppl-output-type 1
done
nlls() { grep -E '^ +[0-9]+  ' "$1"; }
cmp -s <(nlls "$out/llama-4chunks-t3.log") <(nlls "$out/llama-4chunks-t4.log") &&
  say "threads: T=3 and T=4 print the same NLL" || say "threads: T=3 and T=4 DIFFER"

# KLD at N = 40. llama.cpp's own base comes first; the pinfer and floor runs read it.
[[ -s $own ]] || rm -f "$out/llama-base-$q.log"
llama kld-base "$FIN" "$out/llama-base-$q.log" -f "$wiki" --chunks 40 -fa on -t $LT --kl-divergence-base "$own"
llama kld-llama-f16 "$STAT" "$out/llama-$q-vs-f16.log" -fa on -t $LT --kl-divergence-base "$f16" --kl-divergence
pf kld-pinfer-f16 "$STAT" "$out/pinfer-$q-vs-f16.log" eval kld "$m" --base "$f16" -t 4 --check-tokens "$wiki" \
  --json "$out/pinfer-$q-vs-f16.json"
pf kld-pinfer-llama "$STAT" "$out/pinfer-$q-vs-llama-$q.log" eval kld "$m" --base "$own" -t 4 \
  --json "$out/pinfer-$q-vs-llama-$q.json"
llama kld-floor "$STAT" "$out/llama-nofa-vs-llama-fa.log" -fa off -t $LT --kl-divergence-base "$own" --kl-divergence

pf ppl-pinfer "$FIN" "$out/ppl-pinfer.log" eval ppl "$m" --text "$wiki" --out "$out/ppl-pinfer.tsv" -t 4
llama ppl-llama "$FIN" "$out/ppl-llama.log" -f "$wiki" -fa on -t $LT --ppl-output-type 1
rm -f "$own" # 3.1 GB, made by this script; the logs keep its statistics
say "block $q COMPLETE"
