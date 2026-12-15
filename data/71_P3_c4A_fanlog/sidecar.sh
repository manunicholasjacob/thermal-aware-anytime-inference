#!/bin/bash
# 1 Hz: epoch, SoC temp, fan cooling state, hwmon fan rpm and pwm, cpu0 cur freq (kHz), firmware arm clock (Hz), throttled
OUT="$1"; echo "epoch,temp_c,fan_state,fan_rpm,fan_pwm,cpu0_khz,arm_hz,throttled" > "$OUT"
HW=""; for h in /sys/class/hwmon/hwmon*; do [ -f "$h/fan1_input" ] && HW=$h; done
while :; do
  t=$(cat /sys/class/thermal/thermal_zone0/temp); fs=$(cat /sys/class/thermal/cooling_device0/cur_state)
  rpm=""; pwm=""; [ -n "$HW" ] && rpm=$(cat $HW/fan1_input 2>/dev/null) && pwm=$(cat $HW/pwm1 2>/dev/null)
  f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)
  a=$(vcgencmd measure_clock arm | sed 's/.*=//'); th=$(vcgencmd get_throttled | sed 's/.*=//')
  echo "$(date +%s.%N | cut -c1-14),$((t/1000)).$(( (t%1000)/100 )),$fs,$rpm,$pwm,$f,$a,$th" >> "$OUT"
  sleep 1
done
