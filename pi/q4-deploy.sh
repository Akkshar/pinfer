#!/usr/bin/env bash
# Build the three binaries of pi/q4-ab.sh, or (PUSH_ONLY=1) copy the staged
# ones to ~/pi-infer/ab-q4 on the Pi. Only in a booked window.
#
#   bash pi/q4-deploy.sh                 build and stage, nothing on the Pi
#   PUSH_ONLY=1 bash pi/q4-deploy.sh     copy what is staged
#
# old comes from the Pi itself (M9's own binary), so it is the one measured.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
O=(-o HostKeyAlias=172.16.99.10 -o ConnectTimeout=10)
cd "$(dirname "$0")/.."
T=aarch64-unknown-linux-musl
stage=target/pi/ab-q4
ADD=${ADD:-bb27d99}
if [[ ${PUSH_ONLY:-} != 1 ]]; then
  git diff --quiet HEAD || { echo "working tree is not clean; the binaries must match a commit" >&2; exit 1; }
  rm -rf "$stage"; mkdir -p "$stage"
  cargo build --release --locked --target "$T" -p pinfer-cli -p peakops
  cp "target/$T/release/pinfer" "$stage/pinfer-new"
  cp "target/$T/release/peakops" pi/q4-ab.sh "$stage/"
  for crate in pinfer-kernels pinfer-model; do
    exe=$(cargo test --release --locked --target "$T" -p "$crate" --lib --no-run --message-format=json 2>/dev/null |
      grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | sed 's#\\\\#/#g')
    cp "$exe" "$stage/test-$crate"
  done
  # The first change alone, from its commit, in a throwaway checkout.
  add=$(mktemp -d)
  git archive "$ADD" | tar -x -C "$add"
  (cd "$add" && cargo build --release --locked --target "$T" -p pinfer-cli --target-dir "$OLDPWD/target/add")
  cp "target/add/$T/release/pinfer" "$stage/pinfer-add"
  rm -rf "$add"
  printf 'new %s\nadd %s\n' "$(git rev-parse HEAD)" "$(git rev-parse "$ADD")" >"$stage/COMMITS"
  ls -la "$stage"; exit 0
fi
ssh "${O[@]}" "$PI" 'mkdir -p ~/pi-infer/ab-q4'
scp -q "${O[@]}" "$stage"/* "$PI:pi-infer/ab-q4/"
ssh "${O[@]}" "$PI" 'cd ~/pi-infer/ab-q4 && chmod +x pinfer-* peakops test-* q4-ab.sh && cp ../m9v2/pinfer-musl pinfer-old &&
  cp ../ab-prefill/prompts.json . && echo "old $(cat ../m9v2/COMMIT)" >>COMMITS && cat COMMITS && ls'
