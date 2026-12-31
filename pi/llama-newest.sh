#!/usr/bin/env bash
# Exploratory test (docs/llama-four-threads.md, "The newest version"): build the newest llama.cpp unchanged and with
# pi/llama-pieces.patch in a folder of its own on the Pi, then run campaigns/explore-llama-newest.toml. The laptop downloads the
# source (43 MB, checksum below). No install, reboot or sudo beyond pinfer-benchmode. Made from pi/llama-pieces.sh.
#
#   pi/llama-newest.sh launch "2026-12-30 12:25 +0530"     from the laptop (Git Bash), inside the booked slot; the time is the stop-by
#   pi/llama-newest.sh pull                                 from the laptop, once the chain has ended
#   llama-newest.sh chain <stop_s> <laptop_ms> <pi_uptime_ms> <commit> <spec sha256>     on the Pi, started by launch
set -euo pipefail
N=explore-llama-newest
REV=7bbd213072979b31829186d401fdfd8bd917e655
TGZ=8a82eee24222f8657c8d07c08b5bc25c9e5d6c27597fa830a3698f0d13512a5d # sha256 of GitHub's archive of REV
PI=${PI:-akksh@172.16.99.10}
FAN=${FAN:-/sys/class/thermal/cooling_device0/cur_state}
GOV=${GOV:-/sys/devices/system/cpu/cpufreq/policy0/scaling_governor}
O=(-o HostKeyAlias=172.16.99.10 -o ConnectTimeout=15)

launch() {
  cd "$(dirname "$0")/.."
  local stop files commit f # tmp stays global: the EXIT trap needs it
  stop=$(date -d "$1" +%s)
  ((stop > $(date +%s) + 1800)) || { echo "$1 leaves less than 30 minutes" >&2; exit 1; }
  files=(campaigns/$N.toml pi/llama-pieces.patch pi/llama-newest.sh)
  git diff --quiet HEAD -- "${files[@]}" || { echo "commit the spec, the patch and this script first" >&2; exit 1; }
  commit=$(git log -1 --format=%H -- campaigns/$N.toml)
  [[ -n $commit ]] || { echo "campaigns/$N.toml is not in git" >&2; exit 1; }
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  # The committed files, not the working copies (which may have CRLF line ends).
  for f in "${files[@]}"; do git show "HEAD:$f" >"$tmp/${f##*/}"; done
  curl -fsSL --max-time 300 -o "$tmp/llama.cpp-$REV.tar.gz" "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REV"
  echo "$TGZ  $tmp/llama.cpp-$REV.tar.gz" | sha256sum -c >/dev/null || { echo "the downloaded source is not the expected one" >&2; exit 1; }
  ssh "${O[@]}" "$PI" '~/pi-infer/bin/pi-lock status && mkdir -p ~/pi-infer/llama-newest && flock -n ~/pi-infer/llama-newest/chain.lock true' ||
    { echo "the Pi is in use, or this test is already running; nothing was copied" >&2; exit 1; }
  scp -q "${O[@]}" "$tmp"/llama-pieces.patch "$tmp"/llama-newest.sh "$tmp"/llama.cpp-*.tar.gz "$PI:pi-infer/llama-newest/"
  scp -q "${O[@]}" "$tmp/$N.toml" "$PI:pi-infer/campaigns/"
  # `;` not `&&`: otherwise the backgrounded subshell holds ssh open.
  ssh "${O[@]}" "$PI" "cd ~ || exit 1; nohup setsid bash pi-infer/llama-newest/llama-newest.sh chain $stop $(date +%s%3N) \$(awk '{printf \"%d\", \$1 * 1000}' /proc/uptime) \
    $commit $(sha256sum <"$tmp/$N.toml" | cut -c1-64) >>pi-infer/logs/llama-newest.log 2>&1 </dev/null & sleep 2; tail -n 3 ~/pi-infer/logs/llama-newest.log"
}

# The clock on the Pi can be wrong: laptop time is the time at launch plus the Pi's uptime since then.
up_ms() { local u _; read -r u _ </proc/uptime; echo $((${u%.*} * 1000 + 10#${u#*.} * 10)); }
laptop_ms() { echo $((LAPTOP_MS + $(up_ms) - PI_MS0)); }
left() { echo $((STOP_S - $(laptop_ms) / 1000)); }
say() { echo "$(date -u -d "@$(($(laptop_ms) / 1000))" +%FT%TZ) $*"; }
stop() { say "STOP: $*"; exit 1; }
throttled() { vcgencmd get_throttled 2>&1 | cut -d= -f2; }

# The unchanged source first, then the same source with the patch, each in a build folder of its own.
build() {
  local ref=$HOME/pi-infer/llama.cpp src=llama.cpp-$REV b
  cd "$HOME/pi-infer/llama-newest"
  echo "$TGZ  $src.tar.gz" | sha256sum -c
  [[ -d $src ]] || tar xzf "$src.tar.gz"
  if [[ ! -s UNCHANGED ]]; then
    ! grep -q LLAMA_PIECES "$src/ggml/src/ggml-cpu/repack.cpp" || { echo "the source is already patched, but the unchanged build is missing"; return 1; }
    one "$src" build-unchanged
    sha256sum <build-unchanged/bin/llama-bench >UNCHANGED
  fi
  if ! grep -q LLAMA_PIECES "$src/ggml/src/ggml-cpu/repack.cpp"; then
    if command -v patch >/dev/null; then patch -d "$src" -p1 <llama-pieces.patch
    else (cd "$src" && git apply -p1 ../llama-pieces.patch); fi
  fi
  one "$src" build-pieces
}

settings() { grep -E '^(GGML_|CMAKE_(BUILD_TYPE|C_FLAGS|CXX_FLAGS|C_COMPILER|CXX_COMPILER))[A-Z_0-9]*:' "$1/CMakeCache.txt" | sed "s,$HOME/pi-infer/[^;]*,PATH," | sort; }

one() {
  local b=$2 t0=$SECONDS changed
  # The flags of pi/build-llama.sh's pthread build.
  cmake -S "$1" -B "$b" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DGGML_OPENMP=OFF >"$b-cmake.log" 2>&1 || { tail -n 20 "$b-cmake.log"; return 1; }
  # A newer version may have new settings. Those that both versions have must be the same.
  changed=$(awk '{ i = index($0, "="); k = substr($0, 1, i - 1) } NR == FNR { v[k] = $0; next } k in v && v[k] != $0 { print v[k] " -> " $0 }' \
    <(settings "$HOME/pi-infer/llama.cpp/build-pthread") <(settings "$b"))
  [[ -z $changed ]] || { echo "build settings differ from the measured build's:"; echo "$changed"; return 1; }
  nice -n 5 cmake --build "$b" -j 4 --target llama-bench >"$b.log" 2>&1 || { grep -n -m 5 'error' "$b.log"; tail -n 20 "$b.log"; return 1; }
  echo "$b in $((SECONDS - t0)) s: $(sha256sum <"$b/bin/llama-bench" | cut -c1-64)"
}

# Does the setting arrive, and is the other build really unchanged? On the small model, which this test does not measure.
arrives() {
  local p d=$HOME/pi-infer/llama-newest err=$HOME/pi-infer/llama-newest/arrives.err
  local -a a=(-m "$HOME/pi-infer/models/qwen3-0.6b-q8_0.gguf" -t 4 -p 64 -n 0 -r 1 -o jsonl)
  for p in 4 16; do
    LLAMA_PIECES=$p "$d/build-pieces/bin/llama-bench" "${a[@]}" >/dev/null 2>"$err" || { tail -n 5 "$err"; return 1; }
    grep -qx "pieces per thread: $p" "$err" || { echo "LLAMA_PIECES=$p does not arrive"; return 1; }
  done
  LLAMA_PIECES=16 "$d/build-unchanged/bin/llama-bench" "${a[@]}" >/dev/null 2>"$err" || { tail -n 5 "$err"; return 1; }
  ! grep -q "pieces per thread" "$err" || { echo "the unchanged build has the patch"; return 1; }
  echo "both settings arrive, the other build is unchanged"
}

chain() {
  STOP_S=$1 LAPTOP_MS=$2 PI_MS0=$3
  local commit=$4 blob=$5 up rc=0 bad=() lock=pi-infer/bin/pi-lock self=pi-infer/llama-newest/llama-newest.sh
  cd ~
  exec 9>pi-infer/llama-newest/chain.lock
  flock -n 9 || stop "another chain is running"
  say "chain start, pid $$, stop by $(date -u -d "@$STOP_S" +%FT%TZ)"
  $lock status >/dev/null || stop "the lock is held"
  [[ $(uname -r) == 6.12.105-lab+ ]] || bad+=("kernel $(uname -r)")
  [[ $(throttled) == 0x0 ]] || bad+=("throttled=$(throttled)")
  [[ $(cat "$GOV") == ondemand ]] || bad+=("governor")
  [[ -e $FAN ]] || bad+=("no fan device")
  sudo -n /usr/local/sbin/pinfer-benchmode status 2>&1 | grep -q '^benchmode: off' || bad+=("benchmode is not off")
  ((${#bad[@]} == 0)) || stop "$(IFS=';'; echo "${bad[*]}"); nothing was run"
  if [[ ! -s pi-infer/llama-newest/OK ]]; then
    timeout $(($(left) - 1500)) $lock run pi-infer "newest llama.cpp, two builds" -- bash $self build 9>&- || stop "the build failed"
    $lock run pi-infer "newest llama.cpp: setting check" -- bash $self arrives 9>&- || stop "the setting check failed"
    cat pi-infer/llama-newest/build-*/bin/llama-bench | sha256sum >pi-infer/llama-newest/OK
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
  ssh "${O[@]}" "$PI" 'flock -n ~/pi-infer/llama-newest/chain.lock true' || { echo "the test is still running; nothing was copied" >&2; exit 1; }
  local mac='([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}' f
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  ssh "${O[@]}" "$PI" "cd pi-infer && find runs/$N logs/$N.log logs/llama-newest.log -type f -exec sha256sum {} +" >"$tmp/sums"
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
launch) [[ $# -eq 2 ]] || { sed -n 6,8p "$0" >&2; exit 2; }; launch "$2" ;;
chain) [[ $# -eq 6 ]] || exit 2; shift; chain "$@" ;;
build | arrives | pull) "$1" ;;
*) sed -n 6,8p "$0" >&2; exit 2 ;;
esac
