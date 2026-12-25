#!/usr/bin/env bash
# Repeat one published speed ratio on your own Raspberry Pi 5, from a clean clone:
#
#   harness/repro.sh --models DIR --llama-src FILE [options]
#
# It builds pinfer and llama.cpp b13385, runs the two against each other in turns, with the temperature and clock
# checks of the published campaign, and prints your ratio beside the published one. Everything it writes goes into
# target/repro/ of this clone, except the lock file ~/pi-lock while it measures. It needs no root, installs nothing,
# and downloads no model and no source; only cargo fetches the crates of Cargo.lock if they aren't on the machine yet.
# If it is interrupted, run it again: finished runs are kept.
#
#   --models DIR      folder with the GGUF files. models/make_models.sh makes them on a PC; the sha256 is checked.
#   --llama-src FILE  the source tarball of llama.cpp b13385 (address in models/MODELS.toml; the sha256 is checked)
#   --cell CELL       the ratio to repeat, default qwen3-1.7b-q4_0/tg128; --list prints them all
#   --n N             valid runs per engine, default 10 as published (about 30 minutes for the default cell)
#   --bin DIR         use this folder's pinfer and pinfer-lab instead of building them
#   --llama DIR       use this finished llama.cpp build folder instead of building one
#   --benchmode       hold the clock and the fan at maximum with pi/pinfer-benchmode, as the published runs did. Its
#                     header says how to install it; that step needs root and is yours to decide.
#   --dry-run         check everything and print the plan; measure nothing
#
# Exit code: 0 reproduced, 1 not reproduced, 2 not run.
set -euo pipefail
HERE=$PWD
cd "$(dirname "$0")/.."
ROOT=$PWD OUT=$PWD/target/repro
LLAMA_SHA=81120faa4c6f1dad994723933d4dba3d61faea15a3776c404b9da0a5f0edcc79
T=aarch64-unknown-linux-musl
CELL=qwen3-1.7b-q4_0/tg128 N=10 MODELS="" SRC="" BIN="" LLAMA="" BENCH=0 DRY=0
die() { echo "repro: $*" >&2; exit 2; }
usage() { sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "$ROOT/harness/repro.sh"; }
val() { [[ $# -ge 2 && -n $2 ]] || die "$1 needs a value"; }

while [[ $# -gt 0 ]]; do
  case $1 in
    --models) val "$@"; MODELS=$2; shift ;;
    --llama-src) val "$@"; SRC=$2; shift ;;
    --cell) val "$@"; CELL=$2; shift ;;
    --n) val "$@"; N=$2; shift ;;
    --bin) val "$@"; BIN=$2; shift ;;
    --llama) val "$@"; LLAMA=$2; shift ;;
    --benchmode) BENCH=1 ;;
    --dry-run) DRY=1 ;;
    --list) python3 harness/repro.py cells; exit 0 ;;
    -h | --help) usage; exit 0 ;;
    *) die "unknown option $1 (--help lists them)" ;;
  esac
  shift
done
[[ $N =~ ^[1-9][0-9]{0,2}$ ]] || die "--n $N: a number from 1 to 999"
# The paths were given relative to the caller's folder.
abs() { [[ -z $1 || $1 == /* ]] && echo "$1" || echo "$HERE/$1"; }
MODELS=$(abs "$MODELS") SRC=$(abs "$SRC") BIN=$(abs "$BIN") LLAMA=$(abs "$LLAMA")
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || die "needs Python 3.11 or newer"

# 1. Is everything here? Collect every gap before stopping.
gaps=0
gap() { echo "missing: $*" >&2; gaps=1; }
vars=$(python3 harness/repro.py need "$CELL") || exit 2
eval "$vars"
if [[ $(uname -m) != aarch64 ]] || ! grep -q 0xd0b "${CPUINFO:-/proc/cpuinfo}"; then
  gap "a Raspberry Pi 5 (Cortex-A76, 64-bit Linux); this is $(uname -m)"
fi
if [[ -z $MODELS || ! -f $MODELS/$MODEL_FILE ]]; then
  gap "$MODEL_FILE in the --models folder"
elif MODELS=$(realpath "$MODELS"); ! sha256sum -c --status <<<"$MODEL_SHA  $MODELS/$MODEL_FILE"; then
  gap "the right $MODEL_FILE: this one has another sha256, so its speed can't be compared"
fi
if [[ -n $BIN ]]; then
  [[ -x $BIN/pinfer && -x $BIN/pinfer-lab ]] || gap "pinfer and pinfer-lab in $BIN"
else
  command -v cargo >/dev/null || gap "cargo, from rustup (or --bin)"
fi
if [[ -n $LLAMA ]]; then
  [[ -x $LLAMA/bin/llama-bench ]] || gap "bin/llama-bench in $LLAMA"
else
  { command -v cmake && command -v c++; } >/dev/null || gap "cmake and a C++ compiler (or --llama)"
  if [[ -z $SRC || ! -f $SRC ]]; then
    gap "the llama.cpp b13385 tarball (--llama-src)"
  elif SRC=$(realpath "$SRC"); ! sha256sum -c --status <<<"$LLAMA_SHA  $SRC"; then
    gap "the right llama.cpp tarball: $SRC has another sha256"
  fi
fi
if ((BENCH)) && ! sudo -n /usr/local/sbin/pinfer-benchmode status >/dev/null 2>&1; then
  gap "an installed pi/pinfer-benchmode (or leave out --benchmode)"
fi
((gaps)) && [[ $DRY == 0 ]] && die "nothing was built or measured"

# 2. The campaign: one cell, two engines, the published gates.
name=repro-$(tr '/@.' '---' <<<"$CELL")-n$N
mkdir -p "$OUT/bin"
python3 harness/repro.py spec "$CELL" "$N" "$name" "$OUT/bin" "${LLAMA:-$OUT/llama.cpp/build-$LLAMA_BUILD}" \
  "${MODELS:-MODELS}" >"$OUT/$name.toml" || die "could not write the spec"
if ((DRY)); then
  cat "$OUT/$name.toml"
  echo
  if ((gaps)); then echo "dry run: not ready, see the lines that start with 'missing'"; exit 2; fi
  echo "dry run: ready"
  exit 0
fi

# 3. Build.
if [[ -z $BIN ]]; then
  # .cargo/config.toml names a cross gcc for aarch64 glibc; on the Pi itself that is the ordinary cc.
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=cc CARGO_TARGET_DIR=$ROOT/target \
    cargo build --release --locked --target "$T" -p pinfer-cli -p pinfer-lab || die "pinfer did not build"
  BIN=$ROOT/target/$T/release
fi
install -m 755 "$BIN/pinfer" "$BIN/pinfer-lab" "$OUT/bin/"
install -m 755 pi/pinfer-bench.sh "$OUT/bin/pinfer-bench"
if [[ -z $LLAMA && ! -x $OUT/llama.cpp/build-$LLAMA_BUILD/bin/llama-bench ]]; then
  mkdir -p "$OUT/llama.cpp"
  ln -sf "$SRC" "$OUT/llama.cpp/llama.cpp-b13385.tar.gz"
  echo "$LLAMA_SHA  llama.cpp-b13385.tar.gz" >"$OUT/llama.cpp/llama.cpp-b13385.tar.gz.sha256"
  # Without the ceiling, llama.cpp would label itself with the commit of this clone.
  GIT_CEILING_DIRECTORIES=$OUT/llama.cpp LLAMA_BASE=$OUT/llama.cpp ONLY=$LLAMA_BUILD bash pi/build-llama.sh || die "llama.cpp did not build"
fi

# 4. Measure. The runner waits for a cool and idle machine before every run and rejects runs that got too hot.
flags=(--skip-ceilings --spec-dirty --env-snapshot "$ROOT/pi/env-snapshot" --out "$OUT/runs")
if ((BENCH == 0)); then
  flags+=(--no-benchmode)
  echo "note: the published runs held the clock and the fan at maximum; without --benchmode more runs may be rejected"
fi
"$OUT/bin/pinfer-lab" campaign run "$OUT/$name.toml" "${flags[@]}" || die "the runner stopped; run this again to go on"

# 5. Compare.
rc=0
python3 harness/repro.py compare "$CELL" "$N" "$OUT/runs/$name" | tee "$OUT/$name.txt" || rc=$?
exit "$rc"
