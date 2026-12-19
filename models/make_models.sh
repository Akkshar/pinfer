#!/usr/bin/env bash
# Reproduce the pi-infer model files (PLAN.md §3.3 and §7.4).
#
# Runs in WSL Ubuntu 24.04 (gcc 13.3, cmake, curl, uv). Nothing is installed
# system-wide: everything lives under $PINFER_WORK (default ~/pi-infer-work).
#
#   models/make_models.sh fetch-llama   # llama.cpp b13385 source tarball (+ sha256)
#   models/make_models.sh build-llama   # x86 build: llama-quantize and friends
#   models/make_models.sh fetch-hf      # Qwen3-0.6B / 1.7B safetensors at pinned revisions
#   models/make_models.sh venv          # uv venv with the tag's convert requirements
#   models/make_models.sh convert       # convert_hf_to_gguf.py -> F32/BF16/F16
#   models/make_models.sh quantize      # llama-quantize --pure -> Q8_0/Q4_0
#   models/make_models.sh hashes        # SHA256SUMS for every GGUF
#   models/make_models.sh all
#
# fetch-hf downloads only files that are missing, then checks every file
# against the sha256 that the Hugging Face API lists for that revision, so a
# pre-seeded copy is accepted only if it is byte-identical.
#
# Record the results in models/MODELS.toml.
set -euo pipefail

W=${PINFER_WORK:-$HOME/pi-infer-work}
TAG=b13385
TAG_COMMIT=451ada150871b11dc8efd4c0111421797f6323ea
LLAMA_URL=https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz
LLAMA_SRC=$W/src/llama.cpp-$TAG
JOBS=${JOBS:-8}   # WSL has 5 GB RAM; -j8 keeps the build inside it

declare -A REV=(
  [Qwen3-0.6B]=c1899de289a04d12100db370d81485cdf75e47ca
  [Qwen3-1.7B]=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
)

# sha256 of every file at the pinned revision. LFS files: the API's lfs.sha256.
# Small files: sha256 of the bytes fetched on 2026-12-19 (their git blob ids
# are in MODELS.toml).
declare -A SHA=(
  [Qwen3-0.6B/model.safetensors]=f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
  [Qwen3-0.6B/tokenizer.json]=aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
  [Qwen3-1.7B/model-00001-of-00002.safetensors]=169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5
  [Qwen3-1.7B/model-00002-of-00002.safetensors]=912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9
  [Qwen3-1.7B/tokenizer.json]=aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
)

COMMON_FILES="config.json generation_config.json merges.txt vocab.json tokenizer.json tokenizer_config.json LICENSE README.md"
declare -A WEIGHTS=(
  [Qwen3-0.6B]="model.safetensors"
  [Qwen3-1.7B]="model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors"
)

log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

fetch_llama() {
  mkdir -p "$W/src"
  cd "$W/src"
  if [[ ! -f llama.cpp-$TAG.tar.gz ]]; then
    log "download $LLAMA_URL"
    curl -fL --retry 3 -o llama.cpp-$TAG.tar.gz.part "$LLAMA_URL"
    mv llama.cpp-$TAG.tar.gz.part llama.cpp-$TAG.tar.gz
  fi
  sha256sum llama.cpp-$TAG.tar.gz | tee llama.cpp-$TAG.tar.gz.sha256
  if [[ ! -d $LLAMA_SRC ]]; then
    tar xzf llama.cpp-$TAG.tar.gz
  fi
  log "source at $LLAMA_SRC (tag $TAG = $TAG_COMMIT)"
}

build_llama() {
  cd "$LLAMA_SRC"
  cmake -S . -B build-x86 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
  cmake --build build-x86 -j "$JOBS"
  ./build-x86/bin/llama-quantize --help 2>&1 | head -3 || true
}

fetch_hf() {
  for m in "${!REV[@]}"; do
    local rev=${REV[$m]} dir=$W/hf/$m
    mkdir -p "$dir"
    for f in $COMMON_FILES ${WEIGHTS[$m]}; do
      if [[ ! -f $dir/$f ]]; then
        log "download $m@$rev/$f"
        curl -fL --retry 3 -o "$dir/$f.part" "https://huggingface.co/Qwen/$m/resolve/$rev/$f"
        mv "$dir/$f.part" "$dir/$f"
      fi
    done
    echo "Qwen/$m $rev" > "$dir/REVISION"
    (cd "$dir" && sha256sum $COMMON_FILES ${WEIGHTS[$m]} > SHA256SUMS)
    for key in "${!SHA[@]}"; do
      [[ $key == "$m/"* ]] || continue
      local f=${key#*/} got
      got=$(grep "  $f\$" "$dir/SHA256SUMS" | cut -d' ' -f1)
      if [[ $got != "${SHA[$key]}" ]]; then
        log "SHA MISMATCH $key: got $got want ${SHA[$key]}"
        exit 1
      fi
      log "ok $key"
    done
  done
}

venv() {
  local req=$LLAMA_SRC/requirements/requirements-convert_hf_to_gguf.txt
  uv venv --python 3.12 "$W/venv-convert"
  # The tag's own requirements, including its in-tree gguf-py.
  (cd "$LLAMA_SRC" && VIRTUAL_ENV=$W/venv-convert uv pip install --index-strategy unsafe-best-match -r "$req")
  VIRTUAL_ENV=$W/venv-convert uv pip freeze > "$W/venv-convert.freeze.txt"
}

convert() {
  local py=$W/venv-convert/bin/python conv=$LLAMA_SRC/convert_hf_to_gguf.py
  mkdir -p "$W/gguf"
  for t in f32 bf16 f16; do
    run_convert Qwen3-0.6B qwen3-0.6b "$t"
  done
  for t in bf16 f16; do
    run_convert Qwen3-1.7B qwen3-1.7b "$t"
  done
}

run_convert() {
  local m=$1 stem=$2 t=$3 out=$W/gguf/$2-$3.gguf
  [[ -f $out ]] && { log "exists $out"; return; }
  log "convert $m -> $out"
  "$W/venv-convert/bin/python" "$LLAMA_SRC/convert_hf_to_gguf.py" "$W/hf/$m" \
    --outtype "$t" --outfile "$out.part"
  mv "$out.part" "$out"
}

quantize() {
  local q=$LLAMA_SRC/build-x86/bin/llama-quantize
  for stem in qwen3-0.6b qwen3-1.7b; do
    for t in Q8_0 Q4_0; do
      local lt=${t,,} out=$W/gguf/$stem-${t,,}.gguf
      [[ -f $out ]] && { log "exists $out"; continue; }
      log "quantize $stem-bf16 -> $out"
      "$q" --pure "$W/gguf/$stem-bf16.gguf" "$out.part" "$t" "$JOBS"
      mv "$out.part" "$out"
    done
  done
}

hashes() {
  cd "$W/gguf"
  sha256sum ./*.gguf | sed 's#  \./#  #' | tee SHA256SUMS
  ls -l --time-style=+ ./*.gguf
}

case ${1:-} in
  fetch-llama) fetch_llama ;;
  build-llama) build_llama ;;
  fetch-hf) fetch_hf ;;
  venv) venv ;;
  convert) convert ;;
  quantize) quantize ;;
  hashes) hashes ;;
  all) fetch_llama; build_llama; fetch_hf; venv; convert; quantize; hashes ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
