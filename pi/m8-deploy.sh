#!/usr/bin/env bash
# Build M8's Pi binary and copy it, the F16 base and the text to ~/pi-infer/m8.
# Run from Git Bash on the laptop, on the commit the results will cite.
#
#   STAGE_ONLY=1 pi/m8-deploy.sh   build and stage; the Pi isn't touched
#   PUSH_ONLY=1  pi/m8-deploy.sh   copy the staged files (only in a cleared window)
#
# The model files and llama-perplexity are already on the Pi. SHA256SUMS holds
# models/MODELS.toml's hashes for the former; the latter's is taken on the Pi
# at the push, so that a later rebuild would be noticed.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
WSL_HOME=${WSL_HOME:-//wsl.localhost/Ubuntu-24.04/home/akksh}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
cd "$(dirname "$0")/.."
T=aarch64-unknown-linux-musl
stage=target/pi/m8
KLD=$WSL_HOME/pi-infer-work/kld-n40/1.7b-f16.kld
WIKI=$WSL_HOME/pi-infer-work/data/wikitext-2-raw/wiki.test.raw
KLD_SHA=873486946777aae342bbeac940aa4e3b3076ed5f2fa243639fd4e3470cbf4e92
WIKI_SHA=173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08

if [[ ${PUSH_ONLY:-} != 1 ]]; then
  git diff --quiet HEAD || { echo "working tree is not clean; the binary must match a commit" >&2; exit 1; }
  cargo build --release --locked --target "$T" -p pinfer-cli
  rm -rf "$stage" && mkdir -p "$stage"
  cp "target/$T/release/pinfer" "$stage/pinfer-musl"
  cp pi/m8-block.sh pi/m8-chain.sh pi/m8-pace.sh "$stage/"
  git rev-parse HEAD >"$stage/COMMIT"
  {
    (cd "$stage" && sha256sum pinfer-musl m8-block.sh m8-chain.sh m8-pace.sh | sed 's# [ *]#  m8/#')
    echo "$KLD_SHA  m8/data/1.7b-f16.kld"
    echo "$WIKI_SHA  m8/data/wiki.test.raw"
    python - <<'PY'
import tomllib
def walk(o):
    if isinstance(o, dict):
        names = [v for v in o.values() if isinstance(v, str)]
        for n in ("qwen3-1.7b-q8_0.gguf", "qwen3-1.7b-q4_0.gguf"):
            if any(v.rsplit("/", 1)[-1] == n for v in names) and "sha256" in o:
                print(f"{o['sha256']}  models/{n}")
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
walk(tomllib.load(open("models/MODELS.toml", "rb")))
PY
  } | tr -d '\r' >"$stage/SHA256SUMS"
  [[ $(grep -c "models/" "$stage/SHA256SUMS") == 2 ]] || { echo "model hashes not found in MODELS.toml" >&2; exit 1; }
fi
[[ ${STAGE_ONLY:-} == 1 ]] && { echo "staged $(cat "$stage/COMMIT"); nothing copied"; exit 0; }

"${SSH[@]}" 'mkdir -p ~/pi-infer/m8/data ~/pi-infer/runs/m8-quality; df -h --output=avail ~ | tail -1'
"${SCP[@]}" "$stage"/* "$PI:pi-infer/m8/"
"${SSH[@]}" 'test -s ~/pi-infer/m8/data/wiki.test.raw' || "${SCP[@]}" "$WIKI" "$PI:pi-infer/m8/data/"
"${SSH[@]}" "test \"\$(stat -c %s ~/pi-infer/m8/data/1.7b-f16.kld 2>/dev/null)\" = 3099657940" ||
  "${SCP[@]}" "$KLD" "$PI:pi-infer/m8/data/"
"${SSH[@]}" 'cd ~/pi-infer && chmod +x m8/pinfer-musl m8/*.sh &&
  sha256sum llama.cpp/build-default/bin/llama-perplexity >>m8/SHA256SUMS && sha256sum -c m8/SHA256SUMS && m8/pinfer-musl'
