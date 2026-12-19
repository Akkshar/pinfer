#!/usr/bin/env bash
# W1 (M0) checks on the Pi, run under the lock after build-llama.sh:
#   1. llama-cli smoke test on both llama.cpp builds
#   2. does a manual fan state stay put under step_wise? (PLAN.md §9.3)
#   3. pinfer-benchmode on / status / off, with the fan watched for 60 s
#   4. env-snapshot after
set -u
B=$HOME/pi-infer/llama.cpp
M=$HOME/pi-infer/models
FAN=/sys/class/thermal/cooling_device0
Z=/sys/class/thermal/thermal_zone0
rpm() { for h in /sys/class/hwmon/hwmon*; do [[ $(cat "$h/name") == pwmfan ]] && cat "$h/fan1_input"; done; }
sample() { printf '  t=%3ss state=%s rpm=%s temp=%s gov=%s\n' "$1" "$(cat $FAN/cur_state)" "$(rpm)" "$(cat $Z/temp)" "$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor)"; }

echo "## 1. smoke tests"
for b in default pthread; do
  echo "### $b: llama-cli -m qwen3-0.6b-q4_0.gguf -n 16 -st --simple-io"
  timeout 300 "$B/build-$b/bin/llama-cli" -m "$M/qwen3-0.6b-q4_0.gguf" -n 16 \
    -p "The capital of France is" -st --simple-io < /dev/null > "$HOME/pi-infer/logs/smoke-$b.log" 2>&1
  echo "  exit=$?"
  grep -A8 '^> The capital' "$HOME/pi-infer/logs/smoke-$b.log" | grep -v '^$' | head -8
  echo "### $b: llama-completion -no-cnv"
  timeout 300 "$B/build-$b/bin/llama-completion" -m "$M/qwen3-0.6b-q4_0.gguf" -n 16 \
    -p "The capital of France is" -no-cnv < /dev/null 2>/dev/null | tail -c 300
  echo; echo "  exit=${PIPESTATUS[0]}"
done

echo "## 2. manual fan state under step_wise (no benchmode)"
orig=$(cat $FAN/cur_state)
echo "  original state=$orig; writing 4"
echo 4 | sudo tee $FAN/cur_state > /dev/null
for t in 0 10 20 30 40 50 60; do sample $t; [[ $t -lt 60 ]] && sleep 10; done
echo "$orig" | sudo tee $FAN/cur_state > /dev/null
echo "  wrote back $orig"

echo "## 3. pinfer-benchmode"
sudo -n /usr/local/sbin/pinfer-benchmode status
sudo -n /usr/local/sbin/pinfer-benchmode on
for t in 0 15 30 45 60; do sample $t; [[ $t -lt 60 ]] && sleep 15; done
echo "  vcgencmd: $(vcgencmd get_throttled) $(vcgencmd measure_clock arm)"
sudo -n /usr/local/sbin/pinfer-benchmode status
sudo -n /usr/local/sbin/pinfer-benchmode off
sleep 5; sample after-off

echo "## 4. env-snapshot after"
"$HOME/pi-infer/bin/env-snapshot" > "$HOME/pi-infer/logs/env-snapshot-w1-after.txt"
grep -E 'governor|thermal|fan|vc_|pi_lock' "$HOME/pi-infer/logs/env-snapshot-w1-after.txt"
