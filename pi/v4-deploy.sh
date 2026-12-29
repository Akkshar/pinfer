#!/usr/bin/env bash
# Build campaign v4p's Pi binaries and copy them to ~/pi-infer/m9v4 (docs/campaign-v4p.md).
# Run from Git Bash on the laptop, in the repository. The engine is built from SRC, a checkout of the commit
# the campaign will cite: one that is on main and contains fused multiply-add. The chain's scripts come from
# this repository, which may be ahead of main. Copying only; it starts nothing.
#
#   SRC=<checkout> STAGE_ONLY=1 pi/v4-deploy.sh   build and stage, don't touch the Pi
#   PUSH_ONLY=1 pi/v4-deploy.sh                   copy a staged build, inside the booked window
#
# The laptop's checksums (REFS, made by `pi/v4-check.sh refs` from the same commit) go along; without them
# nothing is copied, because the chain couldn't check the engine.
set -euo pipefail
PI=${PI:-akksh@172.16.99.10}
SSH=(ssh -o HostKeyAlias=172.16.99.10 "$PI")
SCP=(scp -q -o HostKeyAlias=172.16.99.10)
cd "$(dirname "$0")/.."
T=aarch64-unknown-linux-musl
FUSED=${FUSED:-cc5efbd}
REFS=${REFS:-target/v4-refs.txt}
stage=target/pi/m9v4
SRC=${SRC:-.}

if [[ ${PUSH_ONLY:-} != 1 ]]; then
  for d in . "$SRC"; do
    git -C "$d" diff --quiet HEAD || { echo "working tree $d is not clean; the binaries and scripts must match a commit" >&2; exit 1; }
  done
  commit=$(git -C "$SRC" rev-parse HEAD)
  git merge-base --is-ancestor "$commit" origin/main || { echo "${commit:0:7} is not on origin/main; the campaign measures main" >&2; exit 1; }
  git merge-base --is-ancestor "$FUSED" "$commit" || { echo "this commit doesn't contain fused multiply-add ($FUSED)" >&2; exit 1; }
  echo "building $commit"
  # COMMIT goes last: a build that fails halfway leaves none, and isn't copied.
  rm -rf "$stage"
  mkdir -p "$stage"
  (cd "$SRC" && cargo build --release --locked --target "$T" -p pinfer-cli -p pinfer-lab)
  cp "$SRC/target/$T/release/pinfer" "$stage/pinfer-musl"
  cp "$SRC/pi/pinfer-bench.sh" "$stage/pinfer-musl-bench"
  cp "$SRC/target/$T/release/pinfer-lab" pi/v4-chain.sh pi/v4-check.sh "$stage/"
  # Unit-test binaries, to check NEON == scalar on the A76 itself.
  for crate in pinfer-kernels pinfer-pool pinfer-model; do
    exe=$(cd "$SRC" && cargo test --release --locked --target "$T" -p "$crate" --lib --no-run --message-format=json 2>/dev/null |
      grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | sed 's#\\\\#/#g')
    # cargo names it with its full path; a relative one is relative to SRC.
    [[ $exe == /* || $exe == ?:/* ]] || exe=$SRC/$exe
    cp "$exe" "$stage/test-$crate"
  done
  echo "$commit" >"$stage/COMMIT"
fi
[[ -s $stage/COMMIT ]] || { echo "nothing is staged in $stage" >&2; exit 1; }
[[ ${STAGE_ONLY:-} == 1 ]] && { echo "staged in $stage (commit $(cat "$stage/COMMIT")); nothing copied"; exit 0; }

[[ $(sed -n 1p "$REFS" 2>/dev/null) == "commit $(cat "$stage/COMMIT")" ]] ||
  { echo "$REFS doesn't hold the laptop's checksums of the staged commit; make them with pi/v4-check.sh refs" >&2; exit 1; }
cp "$REFS" "$stage/v4-refs.txt"
cp campaigns/prompts-v4p.json "$stage/prompts.json"
[[ "prompts $(tr -d '\r' <"$stage/prompts.json" | sha256sum | cut -c1-64)" == "$(sed -n 2p "$REFS")" ]] ||
  { echo "$REFS was made with other prompts than campaigns/prompts-v4p.json" >&2; exit 1; }
# Copying disturbs whoever measures, so it takes the pi-lock. And bash reads a script as it runs: a chain
# waiting for its start would go on in the middle of the new file, so there must be none.
"${SSH[@]}" 'set -e; mkdir -p ~/pi-infer/m9v4; ~/pi-infer/bin/pi-lock acquire pi-infer "copying campaign v4p"
  flock -n ~/pi-infer/m9v4/chain.lock true || { ~/pi-infer/bin/pi-lock release pi-infer; exit 1; }' ||
  { echo "the Pi is in use, or a chain is waiting there (~/pi-infer/logs/v4-chain.log); nothing was copied" >&2; exit 1; }
trap '"${SSH[@]}" "~/pi-infer/bin/pi-lock release pi-infer"' EXIT
"${SCP[@]}" "$stage"/* "$PI:pi-infer/m9v4/"
"${SSH[@]}" 'cd ~/pi-infer/m9v4; chmod +x pinfer* test-* v4-*.sh; sha256sum *' | grep -E '^[0-9a-f]{64} ' | sed 's/ \*/  /' | sort >"$stage.pi-sums"
(cd "$stage" && sha256sum -- *) | sed 's/ \*/  /' | sort >"$stage.sums"
# SAME and chain.lock belong to the Pi; everything staged must have arrived unchanged.
[[ -z $(comm -23 "$stage.sums" "$stage.pi-sums") ]] || { echo "a copy on the Pi differs from the staged file" >&2; exit 1; }
echo "copied and compared $(wc -l <"$stage.sums") files, commit $(cat "$stage/COMMIT")"
