#!/usr/bin/env bash
# Build M6's Pi binaries and copy them to ~/pi-infer/m6 (PLAN.md section 6, W8).
# Run from Git Bash on the laptop, in the repository, on the commit the
# campaigns will cite. Copying only; it starts nothing.
#
# Staged files: pinfer-musl (the usual binary), pinfer-musl-prof (built with
# the `prof` feature, for the per-op profile only; never timed against
# llama.cpp), pinfer-musl-bench (pi/pinfer-bench.sh, the campaign wrapper),
# the unit-test binaries, and the m6-*.sh scripts.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=aarch64-unknown-linux-musl
cd "$ROOT"
stage=target/pi/m6

# PUSH_ONLY=1 copies a staged build (made earlier with STAGE_ONLY=1) to the Pi
# and nothing else, so the build can be done before the booked window and the
# Pi touched only inside it.
if [[ ${PUSH_ONLY:-} != 1 ]]; then
git diff --quiet HEAD || { echo "working tree is not clean; the binaries must match a commit" >&2; exit 1; }
echo "building $(git rev-parse HEAD)"
cargo build --release --locked --target "$T" -p pinfer-cli
cargo build --release --locked --target "$T" -p pinfer-cli --features prof --target-dir target/prof
rm -rf "$stage"
mkdir -p "$stage"
cp "target/$T/release/pinfer" "$stage/pinfer-musl"
cp "target/prof/$T/release/pinfer" "$stage/pinfer-musl-prof"
cp pi/pinfer-bench.sh "$stage/pinfer-musl-bench"
cp pi/m6-kernels.sh pi/m6-chain.sh pi/m6-numa.sh "$stage/"
git rev-parse HEAD >"$stage/COMMIT"
# Unit-test binaries, to check NEON == scalar on the A76 itself.
for crate in pinfer-kernels pinfer-pool pinfer-model; do
  exe=$(cargo test --release --locked --target "$T" -p "$crate" --lib --no-run --message-format=json 2>/dev/null |
    grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | sed 's#\\\\#/#g')
  cp "$exe" "$stage/test-$crate"
done
fi
[[ ${STAGE_ONLY:-} == 1 ]] && { echo "staged in $stage (commit $(cat "$stage/COMMIT")); nothing copied"; exit 0; }

"${SSH[@]}" 'mkdir -p ~/pi-infer/m6'
"${SCP[@]}" "$stage"/* "$PI:pi-infer/m6/"
"${SSH[@]}" 'chmod +x ~/pi-infer/m6/*; ls -l ~/pi-infer/m6; cat ~/pi-infer/m6/COMMIT'
