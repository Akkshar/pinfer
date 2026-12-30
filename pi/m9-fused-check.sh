#!/usr/bin/env bash
# On the Pi, in ~/pi-infer/m9v3: the campaign build against campaign v2's build
# with the campaign's own setting, `--fuse all`. The `same` stage of
# m9-extras.sh uses `pinfer dump`, which runs without the decode fusions.
#
#   ~/pi-infer/bin/pi-lock run pi-infer "M9 fused check" -- ~/pi-infer/m9v3/m9-fused-check.sh
#
#   step  the 300-token prompt of the `same` stage: 150 tokens in one batch, then
#         one token at a time (the decode path). Compared: the log-probabilities
#         of the whole vocabulary at 149 positions (16 bits each,
#         llama-perplexity's format) and the statistics as f64. The new build on
#         1-4 threads against the old one on one thread. No speed is taken, so
#         runs share the board: old T=1 with new T=3, new T=1 with new T=2.
#   long  a prompt of about 2,048 tokens, then 32 greedy tokens, 3 threads for
#         both builds, one run at a time because of the heat. Compared: the text.
# The base file `eval kld` wants is made here: the prompt's tokens and zeros.
# Exit 0 only if all 20 comparisons are identical. Estimated at 12-15 minutes.
set -euo pipefail
cd "${CHECK_DIR:-$HOME/pi-infer/m9v3}"
STAGES=${STAGES:-"step long"}
MODELS=${MODELS_DIR:-$HOME/pi-infer/models}
DATA=${DATA_DIR:-$HOME/pi-infer/m8/data}
OLD=${OLD_BIN:-../m9v2/pinfer-musl}
TEMP=${TEMP_FILE:-/sys/class/thermal/thermal_zone0/temp}
COOL=${COOL:-60000}
read -ra NAMES <<<"${NAMES:-qwen3-1.7b-q8_0 qwen3-1.7b-q4_0 qwen3-0.6b-q8_0 qwen3-0.6b-q4_0}"
temp() { cat "$TEMP"; }
thr() { vcgencmd get_throttled | cut -d= -f2; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
cool() { for _ in $(seq 120); do (($(temp) <= COOL)) && return 0; sleep 2; done; echo "warning: still $(temp) mC"; }

# OLD_FUSE=none turns the fusions off on the old side: with OLD_BIN=./pinfer-musl it checks the fusions alone (campaign v4g).
OLD_FUSE=${OLD_FUSE:-all}
PROMPTS=${PROMPTS:-../ab-prefill/prompts.json} wiki=${TEXT:-$DATA/wiki.test.raw}
for f in "$PROMPTS" "$wiki" "$OLD" ./pinfer-musl; do [[ -r $f ]] || { echo "missing: $f"; exit 2; }; done
for m in "${NAMES[@]}"; do [[ -r $MODELS/$m.gguf ]] || { echo "missing: $m"; exit 2; }; done
[[ $(thr) == 0x0 ]] || { echo "throttled before the start"; exit 4; }
pids=() slots=()
w=$(mktemp -d /dev/shm/m9-fused.XXXXXX)
trap 'kill "${pids[@]}" 2>/dev/null || true; rm -rf "$w"; sudo -n /usr/local/sbin/pinfer-benchmode off' EXIT
trap 'exit 143' INT TERM HUP
sudo -n /usr/local/sbin/pinfer-benchmode on
uname -r; date -Is
echo "new $(cat COMMIT) $(sha256sum <pinfer-musl | cut -c1-64)"
echo "old $(cat "$(dirname "$OLD")/COMMIT") $(sha256sum <"$OLD" | cut -c1-64), --fuse $OLD_FUSE"

# start <slot> <cpus> <command...>: pinned, in the background; output in $w/<slot>.*
start() {
  local s=$1 c=$2; shift 2
  taskset -c "$c" "$@" >"$w/$s.out" 2>"$w/$s.err" &
  pids+=($!) slots+=("$s")
}
# finish: waits for everything started. All of it is killed at 77.5 C, before
# the firmware's 80 C limit, whose throttle bit would stay until a reboot.
finish() {
  local x i peak=0 rc bad=0
  while [[ -n $(jobs -pr) ]]; do
    x=$(temp); ((x > peak)) && peak=$x
    ((x >= 77500)) && { kill "${pids[@]}" 2>/dev/null || true; echo "KILLED at $x mC"; }
    sleep 0.2
  done
  for i in "${!pids[@]}"; do
    rc=0; wait "${pids[$i]}" || rc=$?
    echo "RUN ${slots[$i]} rc=$rc peak_mC=$peak throttled=$(thr)"
    ((rc == 0)) || { tail -3 "$w/${slots[$i]}.err"; bad=1; }
  done
  pids=() slots=()
  [[ $(thr) == 0x0 ]] || { echo "THROTTLE BIT SET, stopping"; exit 4; }
  ((bad == 0)) || exit 3
}
step() { # <slot> <cpus> <binary> <model> <threads> [fusions]
  start "$1" "$2" "$3" eval kld "$MODELS/$4.gguf" --base "$w/base" --stepwise --fuse "${6:-all}" \
    -t "$5" --save-logits "$w/$1.logits" --json "$w/$1.json"
}
sum() { # <slot>: what is compared of a step run
  local n; n=$(stat -c %s "$w/$1.logits")
  ((n == $(stat -c %s "$w/base"))) || { echo "$n bytes of log-probabilities, not the size of the base"; exit 3; }
  { sha256sum <"$w/$1.logits"; python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["summary"], sort_keys=True))' "$w/$1.json"; } >"$w/$1.sum"
  rm -f "$w/$1.logits" "$w/$1.json"
}
long() { # <slot> <binary> <model> [fusions]
  cool
  start "$1" 1-3 "$2" run "$MODELS/$3.gguf" --file "$w/prompt" -n 32 --temp 0 --ignore-eos --fuse "${4:-all}" -t 3
  finish
  grep -oE '[0-9]+ prompt tokens' "$w/$1.err" || { echo "no token count"; exit 3; }
  [[ -s $w/$1.out ]] || { echo "no text"; exit 3; }
  mv "$w/$1.out" "$w/$1.sum"
}
good=0 all=0
verdict() { # <slot> <label>
  all=$((all + 1))
  if cmp -s "$w/old.sum" "$w/$1.sum"; then
    good=$((good + 1)); echo "SAME $2 $(sha256sum <"$w/$1.sum" | cut -c1-16)"
  else
    echo "DIFFERENT $2"; paste -d'\n' "$w/old.sum" "$w/$1.sum" | cut -c1-300
  fi
}

if want step; then
  python3 - "$PROMPTS" "$w/base" "${VOCAB:-151936}" <<'P'
import json, struct, sys
d = json.load(open(sys.argv[1]))
ids = next(p["ids"] for p in d["prompts"] if p["id"] == "r300")
vocab, n = int(sys.argv[3]), len(ids)
with open(sys.argv[2], "wb") as f:
    f.write(b"_logits_" + struct.pack(f"<Iii{n}i", n, vocab, 1, *ids))
    f.write(bytes(2 * (vocab + 4) * (n - 1 - n // 2)))
P
  for m in "${NAMES[@]}"; do
    cool; step old 0 "$OLD" "$m" 1 "$OLD_FUSE"; step new3 1-3 ./pinfer-musl "$m" 3; finish
    cool; step new1 0 ./pinfer-musl "$m" 1; step new2 1,2 ./pinfer-musl "$m" 2; finish
    cool; step new4 0-3 ./pinfer-musl "$m" 4; finish
    sum old
    for t in 1 2 3 4; do sum "new$t"; verdict "new$t" "step $m T=$t"; done
  done
fi
if want long; then
  python3 -c 'import sys; sys.stdout.write(open(sys.argv[1], encoding="utf-8").read()[:int(sys.argv[2])])' "$wiki" "${CHARS:-8700}" >"$w/prompt"
  for m in "${NAMES[@]}"; do
    long old "$OLD" "$m" "$OLD_FUSE"
    long new ./pinfer-musl "$m"
    verdict new "long $m T=3"
  done
fi
echo "result: $good of $all identical"
((all > 0 && good == all))
