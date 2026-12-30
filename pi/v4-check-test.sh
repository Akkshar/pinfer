#!/usr/bin/env bash
# Laptop test of pi/v4-check.sh with a fake Pi (fake pinfer, journalctl, taskset, sudo, clock).
# Needs bash and coreutils only.   bash pi/v4-check-test.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
C=0123456789012345678901234567890123456789
mkdir -p "$T/bin" "$T/m9v4" "$T/ab-prefill" "$T/models"
echo '{"prompts": []}' >"$T/m9v4/prompts.json"
echo 45000 >"$T/temp"
printf '#!/bin/sh\necho "$*" >>"$FAKE/sudo.log"\n' >"$T/bin/sudo"
printf '#!/bin/sh\n[ "$1" = -c ] || exit 9\necho "$2" >>"$FAKE/cpus"\nshift 2\nexec "$@"\n' >"$T/bin/taskset"
# One quiet hour after boot, then KLINES lines in the last KSPAN seconds before 7200 s.
cat >"$T/bin/journalctl" <<'X'
#!/usr/bin/env bash
[[ " $* " == *" -k "* && " $* " == *" -b "* && " $* " == *" short-monotonic "* ]] || exit 9
[[ -n ${KFAIL:-} ]] && { echo "No permission" >&2; exit 1; }
[[ -n ${KEMPTY:-} ]] && exit 0
for i in $(seq 0 99); do printf '[%5d.%06d] pi kernel: boot line %d\n' $((i / 10)) "$i" "$i"; done
for ((i = 1; i <= ${KLINES:-0}; i++)); do printf '[ %d.500000] pi kernel: brcmf_set_channel: reason -52\n' $((7199 - i * ${KSPAN:-290} / KLINES)); done
X
# The output depends on the model and on nothing else, unless a test asks for it.
cat >"$T/fake-pinfer" <<'X'
#!/usr/bin/env bash
[[ $1 == dump ]] || exit 9
shift
while (($#)); do case $1 in --threads) t=$2; shift 2 ;; --out) o=$2; shift 2 ;; --numerics | --prompts) shift 2 ;; *) m=$(basename "$1" .gguf); shift ;; esac; done
[[ -n ${SILENT:-} ]] && { mkdir -p "$o"; exit 0; }
mkdir -p "$o/r300"
echo "$m logits" >"$o/r300/logits.npy"
echo "$m tokens" >"$o/greedy.npy"
echo "ignored $RANDOM" >"$o/meta.json"
[[ "$m T=$t" == "${ODD:-}" ]] && echo x >>"$o/r300/logits.npy"
[[ "$m T=$t" == "${MISSING:-}" ]] && mv "$o/greedy.npy" "$o/greedy.txt"
exit 0
X
chmod +x "$T"/bin/* "$T/fake-pinfer"
cp "$T/fake-pinfer" "$T/m9v4/pinfer-musl"
echo $C >"$T/m9v4/COMMIT"
export FAKE=$T CHECK_DIR=$T/m9v4 MODELS_DIR=$T/models TEMP_FILE=$T/temp UPTIME_FILE=$T/uptime
fails=0 n=0
# try <what> <expected exit code> <expected text> <arguments> [env...]
try() {
  local what=$1 code=$2 text=$3 args=$4 rc=0 out
  shift 4
  read -ra a <<<"$args"
  out=$(env PATH="$T/bin:$PATH" "$@" bash "$here/v4-check.sh" "${a[@]}" 2>&1) || rc=$?
  n=$((n + 1))
  if ((rc == code)) && [[ $out == *"$text"* ]]; then echo "ok   $what"; else
    echo "FAIL $what: exit $rc, want $code with \"$text\"; got: $out"
    fails=$((fails + 1))
  fi
}
is() { n=$((n + 1)); if [[ $2 == "$3" ]]; then echo "ok   $1"; else echo "FAIL $1: \"$2\", want \"$3\""; fails=$((fails + 1)); fi; }
R=$T/m9v4/v4-refs.txt

echo "7200.10 1.00" >"$T/uptime"
try "a silent kernel is quiet" 0 "quiet: 0 kernel lines" quiet
try "29 lines are quiet" 0 "quiet: 29 kernel lines" quiet KLINES=29
try "30 lines are not" 1 "NOT QUIET: 30 kernel lines" quiet KLINES=30
try "one line a second is not" 1 "NOT QUIET: 290 kernel lines" quiet KLINES=290
try "older lines don't count" 0 "kernel lines" quiet KLINES=50 KSPAN=3000
try "an unreadable log is no pass" 2 "can't be read" quiet KFAIL=1
try "an empty log is no pass" 2 "empty" quiet KEMPTY=1
try "count since a given second" 0 "kernel lines: 40 in 1200 s" "count 6000" KLINES=40 KSPAN=1000
try "count wants a number" 2 "usage" "count soon"
echo "120.00 1.00" >"$T/uptime"
try "just after boot is no pass" 1 "only 120 s since boot" quiet

try "refs that depend on the thread count aren't written" 3 "nothing written" "refs $T/fake-pinfer $C $R" "ODD=qwen3-0.6b-q4_0 T=4"
is "no file after that" "$([[ -e $R ]] && echo there || echo none)" none
try "refs wants a full commit" 2 "usage" "refs $T/fake-pinfer 0123456 $R"
try "an engine without output gives no refs" 3 "no output" "refs $T/fake-pinfer $C $R" SILENT=1
try "refs" 0 "qwen3-0.6b-q4_0: 2 files" "refs $T/fake-pinfer $C $R"
is "refs hold two files for each of four models" "$(grep -c '\.npy$' "$R")" 8
is "refs pin no CPU on the laptop" "$([[ -e $T/cpus ]] && echo pinned || echo no)" no

# A stand-in unit-test binary: FAIL_ISA fails in one mode, NO_TESTS runs none.
try "no test binaries is no pass" 3 "no test binaries" tests
cat >"$T/m9v4/test-pinfer-kernels" <<'X'
#!/usr/bin/env bash
[[ "${PINFER_ISA:-neon}" == "${FAIL_ISA:-}" ]] && { echo "test result: FAILED. 3 passed; 1 failed"; exit 101; }
echo "test result: ok. ${NO_TESTS:-4} passed; 0 failed"
X
chmod +x "$T/m9v4/test-pinfer-kernels"
try "unit tests run in both modes" 0 "2 test runs passed" tests
try "a failure in scalar mode fails" 3 "scalar failed" tests FAIL_ISA=scalar
try "a failure in NEON mode fails" 3 "NEON failed" tests FAIL_ISA=neon
try "a binary without tests fails" 3 "ran no tests" tests NO_TESTS=0

want=$(sha256sum <"$T/m9v4/pinfer-musl" | cut -c1-64)
try "the same output passes" 0 "16 of 16 identical" same
is "SAME holds the binary's sha256" "$(cat "$T/m9v4/SAME")" "$want"
is "each model ran on 1 to 4 CPUs" "$(sort "$T/cpus" | uniq -c | awk '{print $1":"$2}' | tr '\n' ' ')" "4:0-3 4:1,2,3 4:2,3 4:3 "
is "benchmode went on and off" "$(sed 's/.* //' "$T/sudo.log" | tr '\n' ' ')" "on off "
try "one different run fails" 3 "only 15 of 16" same "ODD=qwen3-1.7b-q8_0 T=3"
is "and takes the earlier pass away" "$(cat "$T/m9v4/SAME")" ""
is "benchmode is off after a failure" "$(tail -n 1 "$T/sudo.log" | sed 's/.* //')" off
try "a missing file fails" 3 "DIFFERENT qwen3-0.6b-q8_0 T=2" same "MISSING=qwen3-0.6b-q8_0 T=2"
try "no output fails" 3 "no output" same SILENT=1
sed -i "s/^commit .*/commit ${C/0/f}/" "$R"
try "checksums of another commit fail" 3 "the checksums are for commit f" same
sed -i "s/^commit .*/commit $C/" "$R"
echo '{"prompts": [1]}' >"$T/m9v4/prompts.json"
try "other prompts fail" 3 "other prompts" same
echo '{"prompts": []}' >"$T/m9v4/prompts.json"
grep -v qwen3-0.6b-q4_0 "$R" >"$T/r" && cp "$T/r" "$R"
try "a model without checksums fails" 3 "no checksums for qwen3-0.6b-q4_0" same
is "nothing is left behind" "$(find "$T/m9v4" -maxdepth 1 -name 'v4-check.*' | wc -l | tr -d ' ')" 0
# fused: a copy beside a stand-in for m9-fused-check.sh, which has to be called with the fusions off on the old side.
mkdir -p "$T/v4g"; cp "$here/v4-check.sh" "$T/v4g/"
cat >"$T/v4g/m9-fused-check.sh" <<'X'
#!/usr/bin/env bash
cd "$CHECK_DIR" || exit 2
[[ ${STAGES:-step long} == "step long" && $OLD_BIN == ./pinfer-musl && $OLD_FUSE == none && $COOL == 52000 && $PROMPTS == */v4g/prompts-v4g.json && $TEXT == */v4g/long.txt && -s SAME ]] || { echo "wrong settings"; exit 2; }
[[ -n ${SWAP:-} ]] && echo x >>pinfer-musl
echo "result: ${GOOD:-20} of 20 identical"; ((${GOOD:-20} == 20))
X
chmod +x "$T/v4g/"*.sh
own=$here here=$T/v4g F=$T/v4g/SAME-FUSED
: >"$T/m9v4/SAME"
try "fused wants the output check first" 3 "hasn't passed 'same'" fused
sha256sum <"$T/m9v4/pinfer-musl" | cut -c1-64 >"$T/m9v4/SAME"
try "fused passes with 20 of 20" 0 "fusions: identical output" fused
is "and notes the binary" "$(cat "$F")" "$(cat "$T/m9v4/SAME")"
try "the chain's own STAGES don't reach the comparison" 0 "fusions: identical output" fused STAGES="check pilot day1"
try "one difference fails" 1 "19 of 20" fused GOOD=19
is "and takes the note back" "$(cat "$F")" ""
try "a binary swapped meanwhile fails" 3 "changed during the check" fused SWAP=1
is "without a note" "$(cat "$F")" ""
here=$own
try "no argument shows the usage" 2 "refs <pinfer>" ""
echo "$((n - fails)) of $n ok"
((fails == 0))
