#!/usr/bin/env bash
# Exploratory test (docs/llama-four-threads.md): build llama.cpp b13385 with pi/llama-pieces.patch in a folder of its own on
# the Pi, then run campaigns/explore-llama-pieces.toml. No download, install, reboot or sudo beyond pinfer-benchmode.
#
#   pi/llama-pieces.sh launch "2026-12-30 12:25 +0530"     from the laptop (Git Bash), inside the booked slot; the time is the stop-by
#   pi/llama-pieces.sh pull                                 from the laptop, once the chain has ended
#   llama-pieces.sh chain <stop_s> <laptop_ms> <pi_uptime_ms> <commit> <spec sha256>     on the Pi, started by launch
set -euo pipefail
N=explore-llama-pieces
PI=${PI:-akksh@172.16.99.10}
FAN=${FAN:-/sys/class/thermal/cooling_device0/cur_state}
GOV=${GOV:-/sys/devices/system/cpu/cpufreq/policy0/scaling_governor}
O=(-o HostKeyAlias=172.16.99.10 -o ConnectTimeout=15)

launch() {
  cd "$(dirname "$0")/.."
  local stop files commit f # tmp stays global: the EXIT trap needs it
  stop=$(date -d "$1" +%s)
  ((stop > $(date +%s) + 1800)) || { echo "$1 leaves less than 30 minutes" >&2; exit 1; }
  files=(campaigns/$N.toml pi/llama-pieces.patch pi/llama-pieces.sh)
  git diff --quiet HEAD -- "${files[@]}" || { echo "commit the spec, the patch and this script first" >&2; exit 1; }
  commit=$(git log -1 --format=%H -- campaigns/$N.toml)
  [[ -n $commit ]] || { echo "campaigns/$N.toml is not in git" >&2; exit 1; }
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  # The committed files, not the working copies (which may have CRLF line ends).
  for f in "${files[@]}"; do git show "HEAD:$f" >"$tmp/${f##*/}"; done
  ssh "${O[@]}" "$PI" '~/pi-infer/bin/pi-lock status && mkdir -p ~/pi-infer/llama-pieces && flock -n ~/pi-infer/llama-pieces/chain.lock true' ||
    { echo "the Pi is in use, or this test is already running; nothing was copied" >&2; exit 1; }
  scp -q "${O[@]}" "$tmp"/llama-pieces.* "$PI:pi-infer/llama-pieces/"
  scp -q "${O[@]}" "$tmp/$N.toml" "$PI:pi-infer/campaigns/"
  # `;` not `&&`: otherwise the backgrounded subshell holds ssh open.
  ssh "${O[@]}" "$PI" "cd ~ || exit 1; nohup setsid bash pi-infer/llama-pieces/llama-pieces.sh chain $stop $(date +%s%3N) \$(awk '{printf \"%d\", \$1 * 1000}' /proc/uptime) \
    $commit $(sha256sum <"$tmp/$N.toml" | cut -c1-64) >>pi-infer/logs/llama-pieces.log 2>&1 </dev/null & sleep 2; tail -n 3 ~/pi-infer/logs/llama-pieces.log"
}

# The clock on the Pi can be wrong: laptop time is the time at launch plus the Pi's uptime since then.
up_ms() { local u _; read -r u _ </proc/uptime; echo $((${u%.*} * 1000 + 10#${u#*.} * 10)); }
laptop_ms() { echo $((LAPTOP_MS + $(up_ms) - PI_MS0)); }
left() { echo $((STOP_S - $(laptop_ms) / 1000)); }
say() { echo "$(date -u -d "@$(($(laptop_ms) / 1000))" +%FT%TZ) $*"; }
stop() { say "STOP: $*"; exit 1; }
throttled() { vcgencmd get_throttled 2>&1 | cut -d= -f2; }

build() {
  local ref=$HOME/pi-infer/llama.cpp t0=$SECONDS
  cd "$HOME/pi-infer/llama-pieces"
  (cd "$ref" && sha256sum -c llama.cpp-b13385.tar.gz.sha256)
  [[ -d llama.cpp-b13385 ]] || tar xzf "$ref/llama.cpp-b13385.tar.gz"
  if ! grep -q LLAMA_PIECES llama.cpp-b13385/ggml/src/ggml-cpu/repack.cpp; then
    if command -v patch >/dev/null; then patch -d llama.cpp-b13385 -p1 <llama-pieces.patch
    else (cd llama.cpp-b13385 && git apply -p1 ../llama-pieces.patch); fi
  fi
  # The flags of pi/build-llama.sh's pthread build.
  cmake -S llama.cpp-b13385 -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DGGML_OPENMP=OFF >cmake.log 2>&1 || { tail -n 20 cmake.log; return 1; }
  flags() { grep -E '^(GGML_|CMAKE_(BUILD_TYPE|C_FLAGS|CXX_FLAGS|C_COMPILER|CXX_COMPILER))[A-Z_0-9]*:' "$1/CMakeCache.txt" | sed "s,$HOME/pi-infer/[^;]*,PATH," | sort; }
  diff <(flags "$ref/build-pthread") <(flags build) || { echo "the build settings differ from the measured build's"; return 1; }
  nice -n 5 cmake --build build -j 4 --target llama-bench >build.log 2>&1 || { grep -n -m 5 'error' build.log; tail -n 20 build.log; return 1; }
  echo "built in $((SECONDS - t0)) s: $(sha256sum <build/bin/llama-bench | cut -c1-64)"
}

# Does the setting arrive? On the small model, which this test does not measure.
arrives() {
  local p b=$HOME/pi-infer/llama-pieces/build/bin/llama-bench err=$HOME/pi-infer/llama-pieces/arrives.err
  for p in 4 8 16; do
    LLAMA_PIECES=$p "$b" -m "$HOME/pi-infer/models/qwen3-0.6b-q8_0.gguf" -t 4 -p 64 -n 0 -r 1 -o jsonl >/dev/null 2>"$err" || { tail -n 5 "$err"; return 1; }
    grep -qx "pieces per thread: $p" "$err" || { echo "LLAMA_PIECES=$p does not arrive"; return 1; }
  done
  echo "all three settings arrive"
}

chain() {
  STOP_S=$1 LAPTOP_MS=$2 PI_MS0=$3
  local commit=$4 blob=$5 up rc=0 bad=() lock=pi-infer/bin/pi-lock self=pi-infer/llama-pieces/llama-pieces.sh
  cd ~
  exec 9>pi-infer/llama-pieces/chain.lock
  flock -n 9 || stop "another chain is running"
  say "chain start, pid $$, stop by $(date -u -d "@$STOP_S" +%FT%TZ)"
  $lock status >/dev/null || stop "the lock is held"
  [[ $(uname -r) == 6.12.105-lab+ ]] || bad+=("kernel $(uname -r)")
  [[ $(throttled) == 0x0 ]] || bad+=("throttled=$(throttled)")
  [[ $(cat "$GOV") == ondemand ]] || bad+=("governor")
  [[ -e $FAN ]] || bad+=("no fan device")
  sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | grep -q '^benchmode: off' || bad+=("benchmode is not off")
  ((${#bad[@]} == 0)) || stop "$(IFS=';'; echo "${bad[*]}"); nothing was run"
  if [[ ! -s pi-infer/llama-pieces/OK ]]; then
    timeout $(($(left) - 1500)) $lock run pi-infer "llama.cpp build for the four-thread test" -- bash $self build 9>&- || stop "the build failed"
    $lock run pi-infer "llama.cpp four-thread test: setting check" -- bash $self arrives 9>&- || stop "the setting check failed"
    sha256sum <pi-infer/llama-pieces/build/bin/llama-bench >pi-infer/llama-pieces/OK
  fi
  (($(left) > 1200)) || stop "$(left) s left, the runs need 1200"
  up=$(($(up_ms) / 1000))
  say "runs start"
  timeout "$(left)" pi-infer/m9v4/pinfer-lab campaign run "pi-infer/campaigns/$N.toml" --spec-git "$commit" --spec-blob-sha256 "$blob" \
    --laptop-utc "$(laptop_ms)" --stop-by $(((STOP_S - 120) * 1000)) --lock-wait-min 5 9>&- >"pi-infer/logs/$N.log" 2>&1 || rc=$?
  say "rc=$rc $(grep -E "$N s[0-9]+: " "pi-infer/logs/$N.log" | tail -n 1)"
  say "$(pi-infer/m9v4/v4-check.sh count "$up" 2>&1)"
  say "throttled=$(throttled), $(sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | head -n 1), governor $(cat "$GOV")"
  say "chain end"
}

pull() {
  cd "$(dirname "$0")/.."
  ssh "${O[@]}" "$PI" 'flock -n ~/pi-infer/llama-pieces/chain.lock true' || { echo "the test is still running; nothing was copied" >&2; exit 1; }
  local mac='([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}' f
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  ssh "${O[@]}" "$PI" "cd pi-infer && find runs/$N logs/$N.log logs/llama-pieces.log -type f -exec sha256sum {} +" >"$tmp/sums"
  mkdir "$tmp/new"
  cut -c67- "$tmp/sums" | ssh "${O[@]}" "$PI" 'tar -C pi-infer -cf - -T -' | tar -C "$tmp/new" -xf -
  (cd "$tmp/new" && sha256sum --quiet -c "$tmp/sums") || { echo "a copy differs from the Pi's file; nothing was kept" >&2; exit 1; }
  # The board's hardware address stays out of the repository (pi/v4-pull.sh).
  while IFS= read -r f; do sed -b -i -E "s/(macaddr=)$mac/\\1xx:xx:xx:xx:xx:xx/g" "$f"; done < <(grep -rlE "macaddr=$mac" "$tmp/new" || true)
  if grep -rqE "(^|[^0-9A-Fa-f:])$mac([^0-9A-Fa-f:]|\$)" "$tmp/new"; then echo "a hardware address is left; nothing was kept" >&2; exit 1; fi
  mkdir -p data/raw/$N
  cp -r "$tmp/new/runs/$N/." data/raw/$N/
  cp "$tmp"/new/logs/* data/raw/$N/logs/
  echo "copied and checked $(wc -l <"$tmp/sums") files into data/raw/$N"
}

case ${1:-} in
launch) [[ $# -eq 2 ]] || { sed -n 5,7p "$0" >&2; exit 2; }; launch "$2" ;;
chain) [[ $# -eq 6 ]] || exit 2; shift; chain "$@" ;;
build | arrives | pull) "$1" ;;
*) sed -n 5,7p "$0" >&2; exit 2 ;;
esac
