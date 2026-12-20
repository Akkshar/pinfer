#!/usr/bin/env bash
# Build M5's Pi binaries and copy them to ~/pi-infer/m5 (PLAN.md §6, W7). Run
# from Git Bash on the laptop, in the repository. The glibc binary is built in
# WSL first (target aarch64-unknown-linux-gnu, see .cargo/config.toml) and
# expected at target/pi/pinfer-gnu. Copying only; it starts nothing.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=aarch64-unknown-linux-musl
cd "$ROOT"

cargo build --release --locked --target "$T" -p pinfer-cli
[[ -f target/pi/pinfer-gnu ]] || { echo "missing target/pi/pinfer-gnu" >&2; exit 1; }
stage=target/pi/m5
rm -rf "$stage"
mkdir -p "$stage"
cp "target/$T/release/pinfer" "$stage/pinfer-musl"
cp target/pi/pinfer-gnu "$stage/pinfer-gnu"
for b in musl gnu; do cp pi/pinfer-bench.sh "$stage/pinfer-$b-bench"; done
cp pi/m5-kernels.sh pi/m5-chain.sh "$stage/"
# Unit-test binaries, to check NEON == scalar on the A76 itself.
for crate in pinfer-kernels pinfer-pool pinfer-model; do
  exe=$(cargo test --release --locked --target "$T" -p "$crate" --lib --no-run --message-format=json 2>/dev/null |
    grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | sed 's#\\\\#/#g')
  cp "$exe" "$stage/test-$crate"
done

"${SSH[@]}" 'mkdir -p ~/pi-infer/m5'
"${SCP[@]}" "$stage"/* "$PI:pi-infer/m5/"
"${SSH[@]}" 'chmod +x ~/pi-infer/m5/*; ls -l ~/pi-infer/m5'
