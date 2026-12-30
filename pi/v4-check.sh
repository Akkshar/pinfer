#!/usr/bin/env bash
# The checks campaigns v4p and v4g need before they start (docs/campaign-v4p.md, docs/campaign-v4g.md).
#
#   refs <pinfer> <commit> <out>  on the laptop: checksums of the logits, layer outputs and greedy
#                      tokens of this build for all four models. Written only if 1 and 4 threads agree.
#   tests              on the Pi: the unit-test binaries on the A76, NEON and forced scalar.
#   same               on the Pi, under the pi-lock: the installed binary on 1-4 threads against
#                      those checksums (REFS). Only 16 of 16 write SAME with the binary's sha256.
#   fused              on the Pi, under the pi-lock, for v4g: generation with the fusions on (`--fuse all`, what a
#                      campaign measures) against the same binary without them, on 1-4 threads and after a long
#                      prompt. Only 20 of 20 write SAME-FUSED, beside this script. Estimated at 15 to 20 minutes.
#   quiet              on the Pi: exit 0 only if the kernel logged fewer than 30 lines in the last five
#                      minutes. During M9's tests F and G a Wi-Fi driver logged about one per second.
#   count <uptime_s>   on the Pi: the kernel lines since that second after boot, for the report.
#
# M9 compared with the previous campaign's binary. That can't work here: fused multiply-add changes the
# last digits on purpose. `pinfer dump` runs without the decode fusions, which is enough for v4p: it measures
# prompts only. `same` ties the binary without fusions to the laptop's, `fused` ties the fusions to that.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
cd "${CHECK_DIR:-$HOME/pi-infer/m9v4}"
MODELS=${MODELS_DIR:-$HOME/pi-infer/models}
PROMPTS=${PROMPTS:-prompts.json}  # campaigns/prompts-v4p.json, copied by pi/v4-deploy.sh
TEMP=${TEMP_FILE:-/sys/class/thermal/thermal_zone0/temp}
NAMES=(qwen3-1.7b-q8_0 qwen3-1.7b-q4_0 qwen3-0.6b-q8_0 qwen3-0.6b-q4_0)
LIMIT=30 WINDOW_S=300
cpus=([1]=3 [2]=2,3 [3]=1,2,3 [4]=0-3)

up_s() { local u _; read -r u _ <"${UPTIME_FILE:-/proc/uptime}"; echo "${u%.*}"; }
# Kernel lines since <second after boot>. Time since boot, because the Pi's clock is wrong and may be stepped.
count() {
  local all
  all=$(journalctl -k -b -o short-monotonic --no-pager -q) || { echo "the kernel log can't be read" >&2; return 2; }
  # A running kernel has logged something: an empty answer means no access, not silence.
  [[ -n $all ]] || { echo "the kernel log is empty, so it can't be judged" >&2; return 2; }
  awk -v from="$1" '/^\[ *[0-9]+\.[0-9]+\]/ { t = $0; sub(/^\[ */, "", t); sub(/\].*/, "", t); if (t + 0 >= from + 0) n++ } END { print n + 0 }' <<<"$all"
}
# sums <binary> <model> <threads>: one line per output file, "<sha256> <model>/<file>"
sums() {
  local f
  rm -rf "${w:?}/dump"
  "${pin[@]}" "$1" dump --threads "$3" --numerics quant --prompts "$PROMPTS" --out "$w/dump" "$MODELS/$2.gguf" >/dev/null
  (cd "$w/dump" && find . -type f -name '*.npy' | sort) >"$w/list"
  [[ -s $w/list ]] || { echo "no output for $2" >&2; return 3; }
  while read -r f; do echo "$(sha256sum <"$w/dump/$f" | cut -c1-64) $2/${f#./}"; done <"$w/list"
}
prompts_sha() { tr -d '\r' <"$PROMPTS" | sha256sum | cut -c1-64; }
sha() { sha256sum <"$1" | cut -c1-64; }
pin=()

case ${1:-} in
quiet)
  up=$(up_s)
  ((up >= WINDOW_S)) || { echo "NOT QUIET: only $up s since boot, $WINDOW_S needed"; exit 1; }
  n=$(count $((up - WINDOW_S)))
  ((n < LIMIT)) || { echo "NOT QUIET: $n kernel lines in the last $WINDOW_S s, limit $LIMIT"; exit 1; }
  echo "quiet: $n kernel lines in the last $WINDOW_S s"
  ;;
count)
  [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "usage: v4-check.sh count <uptime_s>" >&2; exit 2; }
  n=$(count "$2")
  echo "kernel lines: $n in $(($(up_s) - $2)) s"
  ;;
refs)
  [[ $# -eq 4 && $3 =~ ^[0-9a-f]{40}$ ]] || { echo "usage: v4-check.sh refs <pinfer> <full commit> <out>" >&2; exit 2; }
  w=$(mktemp -d ./v4-check.XXXXXX)
  trap 'rm -rf "$w"' EXIT
  { echo "commit $3"; echo "prompts $(prompts_sha)"; } >"$w/refs"
  for m in ${ONLY:-"${NAMES[@]}"}; do  # ONLY=<model>: one at a time, to be joined afterwards
    sums "$2" "$m" 1 >"$w/t1"
    sums "$2" "$m" 4 >"$w/t4"
    cmp -s "$w/t1" "$w/t4" || { echo "$m: 1 and 4 threads differ on the laptop; nothing written"; exit 3; }
    cat "$w/t1" >>"$w/refs"
    echo "$m: $(wc -l <"$w/t1") files"
  done
  cp "$w/refs" "$4"
  ;;
tests)
  n=0
  for t in ./test-*; do
    [[ -x $t ]] || { echo "no test binaries"; exit 3; }
    for isa in "" scalar; do
      echo "-- $t ${isa:-NEON}"
      out=$(env ${isa:+PINFER_ISA=$isa} "$t" --quiet 2>&1) || { tail -n 20 <<<"$out"; echo "$t ${isa:-NEON} failed"; exit 3; }
      # A binary without tests would pass too.
      grep -E '^test result: ok\. [1-9]' <<<"$out" || { echo "$t ran no tests"; exit 3; }
      n=$((n + 1))
    done
  done
  echo "$n test runs passed"
  ;;
same)
  REFS=${REFS:-v4-refs.txt}
  : >SAME
  bin=$(sha pinfer-musl)
  [[ "commit $(cat COMMIT)" == "$(sed -n 1p "$REFS")" ]] || { echo "the checksums are for $(sed -n 1p "$REFS"), installed is $(cat COMMIT)"; exit 3; }
  [[ "prompts $(prompts_sha)" == "$(sed -n 2p "$REFS")" ]] || { echo "the checksums are for other prompts"; exit 3; }
  w=$(mktemp -d ./v4-check.XXXXXX)
  trap 'rm -rf "$w"; sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
  trap 'exit 143' INT TERM HUP
  sudo -n /usr/local/sbin/pinfer-benchmode on
  echo "same: pinfer-musl $bin, commit $(cat COMMIT), against the laptop's checksums"
  good=0
  for m in "${NAMES[@]}"; do
    grep -E "^[0-9a-f]{64} $m/" "$REFS" >"$w/want" || { echo "no checksums for $m"; exit 3; }
    for t in 1 2 3 4; do
      for _ in $(seq 120); do (($(cat "$TEMP") <= 55000)) && break; sleep 5; done
      pin=(taskset -c "${cpus[$t]}")
      sums ./pinfer-musl "$m" "$t" >"$w/got"
      if cmp -s "$w/want" "$w/got"; then
        echo "SAME $m T=$t $(wc -l <"$w/got") files"
        good=$((good + 1))
      else
        echo "DIFFERENT $m T=$t: $(diff "$w/want" "$w/got" | grep -c '^>' || true) of $(wc -l <"$w/got") files"
      fi
    done
  done
  ((good == 16)) || { echo "only $good of 16 identical"; exit 3; }
  [[ $(sha pinfer-musl) == "$bin" ]] || { echo "the binary changed during the check"; exit 3; }
  echo "$bin" >SAME
  echo "16 of 16 identical"
  ;;
fused)
  : >"$here/SAME-FUSED"
  bin=$(sha pinfer-musl)
  [[ -s SAME && $(cat SAME) == "$bin" ]] || { echo "the binary hasn't passed 'same'"; exit 3; }
  # The long prompts start at up to 52 °C: from 60 °C one of M9's reached the script's own limit of 77.5 °C.
  # STAGES: the chain exports its own, and with that one the script would compare nothing.
  STAGES="step long" CHECK_DIR=$PWD OLD_BIN=./pinfer-musl OLD_FUSE=none PROMPTS=$here/prompts-v4g.json TEXT=$here/long.txt COOL=52000 "$here/m9-fused-check.sh"
  [[ $(sha pinfer-musl) == "$bin" ]] || { echo "the binary changed during the check"; exit 3; }
  echo "$bin" >"$here/SAME-FUSED"
  echo "fusions: identical output"
  ;;
*)
  sed -n '2,15p' "$0" >&2
  exit 2
  ;;
esac
