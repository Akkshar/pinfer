#!/usr/bin/env bash
# Test harness/repro.sh from a clean clone on any Linux box (not the Pi), with stand-in engines and the real runner:
#   cargo build -p pinfer-lab && bash harness/repro-test.sh [target/debug/pinfer-lab]
# The clone gets a 4 KiB model and gates that a PC passes; nothing here says anything about speed.
set -euo pipefail
cd "$(dirname "$0")/.."
LAB=$(realpath "${1:-target/debug/pinfer-lab}")
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL $*"; tail -20 "$T/out"; exit 1; }
git clone -q "$PWD" "$T/clone"
cd "$T"
mkdir -p home bin models pi-bin llama/bin
printf 'CPU part\t: 0xd0b\n' >cpuinfo
printf '#!/bin/sh\necho aarch64\n' >bin/uname
head -c 4096 /dev/zero >models/qwen3-1.7b-q4_0.gguf
sha=$(sha256sum models/qwen3-1.7b-q4_0.gguf | cut -d' ' -f1)
for f in clone/campaigns/results-*.toml; do
  sed -i -E "s/^(max_temp_c|start_temp_c|max_busy_cpus|max_proc_pct) = .*/\1 = 100000.0/; s/^(canary_min_ghz|min_sample_clock_ghz) = .*/\1 = 0.0/
    s/^(cooldown_cap_s|busy_wait_cap_s) = .*/\1 = 1/; s/^busy_window_s = .*/busy_window_s = 0.1/
    s/^sha256 = .*/sha256 = \"$sha\"/; s/^size = .*/size = 4096/" "$f"
done
# engine <file> <tg tok/s>
engine() {
  cat >"$1" <<B
#!/bin/sh
echo '{"n_prompt":512,"n_gen":0,"n_depth":0,"avg_ts":50.0,"stddev_ts":0.0,"samples_ts":[50.0]}'
echo '{"n_prompt":0,"n_gen":128,"n_depth":0,"avg_ts":$2,"stddev_ts":0.0,"samples_ts":[$2]}'
B
  chmod +x "$1"
}
ratio=$(python3 -c 'import json; print(json.load(open("clone/docs/repro-cells.json"))["qwen3-1.7b-q4_0/tg128"]["ratio"])')
engine llama/bin/llama-bench 10.0
engine pi-bin/pinfer "$(python3 -c "print(10 * $ratio)")"
cp "$LAB" pi-bin/pinfer-lab
chmod +x bin/uname
repro() { env PATH="$T/bin:$PATH" HOME="$T/home" CPUINFO="$T/cpuinfo" bash clone/harness/repro.sh "$@" >out 2>&1; }

rc=0; repro --dry-run || rc=$?
[[ $rc == 2 ]] && grep -q 'missing: qwen3-1.7b-q4_0.gguf' out && grep -q 'tarball' out || fail "gaps not named ($rc)"
rc=0; repro --models models --bin pi-bin --llama llama --n 2 --dry-run || rc=$?
[[ $rc == 0 ]] && grep -q 'dry run: ready' out || fail "dry run ($rc)"
echo x >>models/qwen3-1.7b-q4_0.gguf
rc=0; repro --models models --bin pi-bin --llama llama --n 2 || rc=$?
[[ $rc == 2 ]] && grep -q 'another sha256' out && [[ ! -e clone/target/repro/runs ]] || fail "wrong model accepted ($rc)"
head -c 4096 /dev/zero >models/qwen3-1.7b-q4_0.gguf
echo "ok   refuses what is missing or different"

rc=0; repro --models models --bin pi-bin --llama llama --n 2 || rc=$?
[[ $rc == 0 ]] && grep -q '^REPRODUCED' out || fail "matching engines ($rc)"
echo "ok   a matching ratio is reproduced"
engine pi-bin/pinfer 5.0
rc=0; repro --models models --bin pi-bin --llama llama --n 3 || rc=$?
[[ $rc == 1 ]] && grep -q 'NOT REPRODUCED' out || fail "different engines ($rc)"
echo "ok   a different ratio is not"
[[ $(ls -A home) == "" || $(ls -A home) == pi-lock.d ]] || fail "left in HOME: $(ls -A home)"
[[ -z $(git -C clone status --porcelain | grep -v campaigns/) ]] || fail "the clone is dirty"
echo "ok   nothing left outside target/repro"
