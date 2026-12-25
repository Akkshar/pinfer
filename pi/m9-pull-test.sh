#!/usr/bin/env bash
# Test pi/m9-pull.sh on the laptop with a stand-in for ssh: a folder plays the Pi.
set -uo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
P=$T/pi/pi-infer
mkdir -p "$P/runs/results-v2a/thermal" "$P/logs" "$T/bin"
printf '{"a":1}\n' >"$P/runs/results-v2a/runs.jsonl"
printf 'x\r\ny' >"$P/runs/results-v2a/thermal/a b.txt"
echo prof >"$P/logs/m9-extras-prof-20261224T000000Z.log"
echo old >"$P/logs/m9-extras-load-20250101T000000Z.log"
echo "extras prof rc=0 log=pi-infer/logs/m9-extras-prof-20261224T000000Z.log" >"$P/logs/m9-chain.log"
# ssh -o .. -o .. host command...: run the command with the folder as home.
cat >"$T/bin/ssh" <<E2
#!/usr/bin/env bash
while [[ \$1 == -o ]]; do shift 2; done
shift
cd "$T/pi" && HOME="$T/pi" bash -c "\$*"
rc=\$?
[[ -e "$T/corrupt" ]] && echo changed >>"$P/runs/results-v2a/runs.jsonl"
exit \$rc
E2
printf '#!/bin/sh\n[ -e "%s/running" ]\n' "$T" >"$T/bin/pgrep"
printf '#!/bin/sh\necho throttled=0x0\n' >"$T/bin/vcgencmd"
chmod +x "$T"/bin/*
pull() { PATH="$T/bin:$PATH" RAW="$T/raw" bash pi/m9-pull.sh "$@" >"$T/out" 2>&1; }

touch "$T/running"; pull; rc=$?
ok "refuses while a chain runs" '((rc != 0)) && grep -q "still running" "$T/out" && [[ ! -e $T/raw ]]'
rm "$T/running"
touch "$T/corrupt"; pull; rc=$?
ok "keeps nothing if a copy differs" '((rc != 0)) && grep -q "nothing was kept" "$T/out" && [[ ! -e $T/raw ]]'
rm "$T/corrupt"; printf '{"a":1}\n' >"$P/runs/results-v2a/runs.jsonl"
pull; rc=$?
ok "copies" '((rc == 0)) && cmp -s "$P/runs/results-v2a/thermal/a b.txt" "$T/raw/results-v2a/thermal/a b.txt"'
ok "names what is missing" 'grep -q "missing results-v2b" "$T/out" && grep -q "throttled=0x0" "$T/out"'
ok "takes the extras logs the chain names, no others" '[[ $(ls "$T/raw/m9v2-extras" | tr "\n" " ") == "m9-chain.log m9-extras-prof-20261224T000000Z.log " ]]'
pull "../x"; rc=$?
ok "refuses a bad name" '((rc == 2))'
((fail)) && cat "$T/out"
exit $fail
