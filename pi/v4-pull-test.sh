#!/usr/bin/env bash
# Test pi/v4-pull.sh on the laptop with a stand-in for ssh: a folder plays the Pi.
set -uo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
P=$T/pi/pi-infer
mkdir -p "$P/runs/results-v4p-day1/thermal" "$P/logs" "$T/bin"
printf '{"a":1}\n' >"$P/runs/results-v4p-day1/runs.jsonl"
printf 'x\r\ny' >"$P/runs/results-v4p-day1/thermal/a b.txt"
A=0a:1B:2c; A=$A:3d:4e:5f # made up; in two parts, so that no address stands in this file
mkdir -p "$P/runs/results-v4p-day1/env"
printf 'cmdline\ta=1 smsc95xx.macaddr=%s b=2\r\nbios 12:34:56\n' "$A" >"$P/runs/results-v4p-day1/env/s 01.txt"
echo prof >"$P/logs/v4-check-same-20261224T000000Z.log"
echo old >"$P/logs/v4-check-same-20250101T000000Z.log"
echo "check same rc=0 log=pi-infer/logs/v4-check-same-20261224T000000Z.log" >"$P/logs/v4-chain.log"
# ssh -o .. -o .. host command...: run the command with the folder as home.
cat >"$T/bin/ssh" <<E2
#!/usr/bin/env bash
while [[ \$1 == -o ]]; do shift 2; done
shift
cd "$T/pi" && HOME="$T/pi" bash -c "\$*"
rc=\$?
[[ -e "$T/corrupt" ]] && echo changed >>"$P/runs/results-v4p-day1/runs.jsonl"
exit \$rc
E2
printf '#!/bin/sh\n[ -e "%s/running" ]\n' "$T" >"$T/bin/pgrep"
printf '#!/bin/sh\necho throttled=0x0\n' >"$T/bin/vcgencmd"
chmod +x "$T"/bin/*
pull() { PATH="$T/bin:$PATH" RAW="$T/raw" bash pi/v4-pull.sh "$@" >"$T/out" 2>&1; }

touch "$T/running"; pull; rc=$?
ok "refuses while a chain runs" '((rc != 0)) && grep -q "still running" "$T/out" && [[ ! -e $T/raw ]]'
rm "$T/running"
touch "$T/corrupt"; pull; rc=$?
ok "keeps nothing if a copy differs" '((rc != 0)) && grep -q "nothing was kept" "$T/out" && [[ ! -e $T/raw ]]'
rm "$T/corrupt"; printf '{"a":1}\n' >"$P/runs/results-v4p-day1/runs.jsonl"
pull; rc=$?
ok "copies" '((rc == 0)) && cmp -s "$P/runs/results-v4p-day1/thermal/a b.txt" "$T/raw/results-v4p-day1/thermal/a b.txt"'
ok "names what is missing" 'grep -q "missing results-v4p-day2" "$T/out" && grep -q "throttled=0x0" "$T/out"'
ok "takes the logs the chain names, no others" '[[ $(ls "$T/raw/v4p-logs" | tr "\n" " ") == "v4-chain.log v4-check-same-20261224T000000Z.log " ]]'
printf 'cmdline\ta=1 smsc95xx.macaddr=xx:xx:xx:xx:xx:xx b=2\r\nbios 12:34:56\n' >"$T/want"
ok "masks the hardware address in the copy only" 'cmp -s "$T/want" "$T/raw/results-v4p-day1/env/s 01.txt" && grep -q "$A" "$P/runs/results-v4p-day1/env/s 01.txt" && grep -q "masked in 1$" "$T/out"'
rm -r "$T/raw"; echo "eth0 $A" >>"$P/runs/results-v4p-day1/env/s 01.txt"; pull; rc=$?
ok "keeps nothing if an address is left elsewhere" '((rc != 0)) && grep -q "address is left in: runs/results-v4p-day1/env/s 01.txt" "$T/out" && ! grep -q "$A" "$T/out" && [[ ! -e $T/raw ]]'
# Campaign v4g: its own runs, logs and folder.
G=$P/runs/results-v4g-day1-d2048
mkdir -p "$G"; printf '{"g":1}\n' >"$G/runs.jsonl"
for f in v4-check-fused-20261230T000000Z results-v4g-day1-d2048-20261230T010000Z results-v4p-day1-20261228T000000Z; do echo x >"$P/logs/$f.log"; done
echo "log=pi-infer/logs/v4-check-fused-20261230T000000Z.log log=pi-infer/logs/results-v4g-day1-d2048-20261230T010000Z.log" >"$P/logs/v4g-chain.log"
export CAMPAIGN=v4g; pull; rc=$?
ok "copies v4g's runs, not v4p's" '((rc == 0)) && [[ $(ls "$T/raw" | tr "\n" " ") == "results-v4g-day1-d2048 v4g-logs " ]] && grep -q "missing results-v4g-day2-tg128" "$T/out"'
ok "and the logs of its chain" '[[ $(ls "$T/raw/v4g-logs" | tr "\n" " ") == "results-v4g-day1-d2048-20261230T010000Z.log v4-check-fused-20261230T000000Z.log v4g-chain.log " ]]'
((fail)) && cat "$T/out"
exit $fail
