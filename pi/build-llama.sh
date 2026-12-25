#!/usr/bin/env bash
# Build llama.cpp b13385 natively on the Pi (PLAN.md §3.7): the default
# (OpenMP) build and the pthread build (-DGGML_OPENMP=OFF). Run it under the
# lock, e.g.
#   nohup ~/pi-infer/bin/pi-lock run pi-infer "llama.cpp b13385 builds" -- \
#     ~/pi-infer/bin/build-llama.sh > ~/pi-infer/logs/build-llama.log 2>&1 &
set -euo pipefail

TAG=b13385
BASE=${LLAMA_BASE:-$HOME/pi-infer/llama.cpp}
SRC=$BASE/llama.cpp-$TAG
JOBS=${JOBS:-4}

cd "$BASE"
sha256sum -c llama.cpp-$TAG.tar.gz.sha256
[[ -d $SRC ]] || tar xzf llama.cpp-$TAG.tar.gz

# No internet on the wire: no prebuilt UI download, no OpenSSL; tests are
# not needed on the Pi.
COMMON=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF)

build() {
  local name=$1; shift
  echo "== [$(date -Is)] configure $name: ${COMMON[*]} $*"
  cmake -S "$SRC" -B "$BASE/build-$name" "${COMMON[@]}" "$@"
  echo "== [$(date -Is)] build $name (-j$JOBS)"
  local t0=$SECONDS
  cmake --build "$BASE/build-$name" -j "$JOBS"
  echo "== [$(date -Is)] built $name in $((SECONDS - t0)) s"
  grep -E '^(GGML_OPENMP|GGML_NATIVE|CMAKE_C_FLAGS|GGML_CPU_ARM_ARCH|CMAKE_BUILD_TYPE):' \
    "$BASE/build-$name/CMakeCache.txt" || true
  "$BASE/build-$name/bin/llama-cli" --version 2>&1 | head -5 || true
}

# ONLY=default or ONLY=pthread builds just that one (harness/repro.sh).
[[ ${ONLY:-default} != default ]] || build default
[[ ${ONLY:-pthread} != pthread ]] || build pthread -DGGML_OPENMP=OFF
echo "== [$(date -Is)] builds done"
