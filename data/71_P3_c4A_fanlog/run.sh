#!/bin/bash
# 71_P3_c4A_fanlog. Runner: cd job && timeout MAX_MIN m bash run.sh > job.out 2>&1. Writes only in this folder.
set -u
JOB="$(cd "$(dirname "$0")" && pwd)"; R="$JOB/results"; mkdir -p "$R"; cd "$JOB" || exit 1
ts(){ date -u +%FT%TZ; }
ORIG_GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
setgov(){ for c in 0 1 2 3; do echo "$1" | sudo tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor >/dev/null; done; }
SC=""
cleanup(){ [ -n "$SC" ] && kill "$SC" 2>/dev/null; setgov "$ORIG_GOV"; echo "[$(ts)] cleanup: governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
trap cleanup EXIT; trap 'exit 130' INT TERM
{ echo "start $(ts)"; echo "orig_governor=$ORIG_GOV"; for c in /sys/class/thermal/cooling_device*; do echo "$c type=$(cat $c/type) max=$(cat $c/max_state)"; done;
  python3 -c "import onnxruntime;print('ort',onnxruntime.__version__)"; vcgencmd bootloader_version | head -1; } > "$R/meta.txt" 2>&1
setgov ondemand    # the governor the same-week E0, E0b and L2-pilot records show (C4 itself did not record one)
echo "run_governor=ondemand" >> "$R/meta.txt"
bash "$JOB/sidecar.sh" "$R/sidecar_1hz.csv" & SC=$!
python3 "$JOB/c4fan.py" "$R/c4fan_runs.json" > "$R/c4fan.log" 2>&1; rc=$?
echo "end $(ts) rc=$rc" >> "$R/meta.txt"
n=$(python3 -c "import json;print(len(json.load(open('$R/c4fan_runs.json'))))" 2>/dev/null || echo 0)
[ "$n" -ge 40 ] && echo "runs=$n" > "$JOB/DONE"
exit $rc
