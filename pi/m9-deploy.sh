#!/usr/bin/env bash
# Build M9's Pi binaries and copy them to ~/pi-infer/m9v3 (METHOD.md sections 9 and 11).
# Run from Git Bash on the laptop, in the repository, on the commit the
# campaigns will cite. Copying only; it starts nothing.
#
# Staged files: pinfer-musl (the usual binary), pinfer-musl-prof (built with
# the `prof` feature, for the per-op profile only; never timed against
# llama.cpp), pinfer-musl-bench (pi/pinfer-bench.sh, the campaign wrapper),
# the unit-test binaries, the m9-*.sh scripts, and this commit's pinfer-lab
# (depth tests, --stop-by). ~/pi-infer/bin, with the membw and peakops that every
# campaign so far used, is left alone.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=aarch64-unknown-linux-musl
cd "$ROOT"
stage=target/pi/m9v3

# PUSH_ONLY=1 copies a staged build (made earlier with STAGE_ONLY=1) to the Pi
# and nothing else, so the build can be done before the booked window and the
# Pi touched only inside it.
if [[ ${PUSH_ONLY:-} != 1 ]]; then
git diff --quiet HEAD || { echo "working tree is not clean; the binaries must match a commit" >&2; exit 1; }
echo "building $(git rev-parse HEAD)"
cargo build --release --locked --target "$T" -p pinfer-cli -p pinfer-lab
cargo build --release --locked --target "$T" -p pinfer-cli --features prof --target-dir target/prof
rm -rf "$stage"
mkdir -p "$stage"
cp "target/$T/release/pinfer" "$stage/pinfer-musl"
cp "target/prof/$T/release/pinfer" "$stage/pinfer-musl-prof"
cp pi/pinfer-bench.sh "$stage/pinfer-musl-bench"
cp "target/$T/release/pinfer-lab" pi/m9-chain.sh pi/m9-extras.sh pi/m9-cached.py "$stage/"
git rev-parse HEAD >"$stage/COMMIT"
# Unit-test binaries, to check NEON == scalar on the A76 itself.
for crate in pinfer-kernels pinfer-pool pinfer-model; do
  exe=$(cargo test --release --locked --target "$T" -p "$crate" --lib --no-run --message-format=json 2>/dev/null |
    grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | sed 's#\\\\#/#g')
  cp "$exe" "$stage/test-$crate"
done
fi
[[ ${STAGE_ONLY:-} == 1 ]] && { echo "staged in $stage (commit $(cat "$stage/COMMIT")); nothing copied"; exit 0; }

# Bash reads a script as it runs: a chain that waits for its start would go on
# in the middle of the new file. Stop it first, and queue it again afterwards.
"${SSH[@]}" 'mkdir -p ~/pi-infer/m9v3; flock -n ~/pi-infer/m9v3/chain.lock true' ||
  { echo "a chain is waiting or running on the Pi (~/pi-infer/logs/m9-chain.log); nothing was copied" >&2; exit 1; }
"${SCP[@]}" "$stage"/* "$PI:pi-infer/m9v3/"
"${SSH[@]}" 'chmod +x ~/pi-infer/m9v3/*; ls -l ~/pi-infer/m9v3; cat ~/pi-infer/m9v3/COMMIT'
