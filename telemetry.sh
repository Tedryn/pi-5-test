#!/bin/bash
# telemetry.sh - runs ON THE PI. Writes one CSV row every N seconds until killed.
# Usage: telemetry.sh <output_csv> [interval_seconds]
# bench.py uploads this file to the Pi and starts/stops it for you.
# Uses only built-in tools (vcgencmd, /proc, date, awk). Nothing to install.
# Anything it cannot read is written as NA (never invented).

OUT="$1"
INTERVAL="${2:-5}"
[ -z "$OUT" ] && { echo "usage: $0 <out.csv> [interval_s]" >&2; exit 1; }

echo "epoch,timestamp_utc,temp_c,cpu_freq_mhz,cpu_pct,ram_pct,ram_avail_mb,swap_used_mb,throttled,load1" > "$OUT"

read_temp() {
  local t
  t=$(vcgencmd measure_temp 2>/dev/null | grep -oE '[0-9]+\.?[0-9]*')
  if [ -z "$t" ] && [ -r /sys/class/thermal/thermal_zone0/temp ]; then
    t=$(awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp)
  fi
  echo "${t:-NA}"
}

# prints: idle_jiffies total_jiffies (all CPUs combined)
cpu_sample() {
  awk '/^cpu /{idle=$5+$6; tot=0; for(i=2;i<=9;i++) tot+=$i; print idle, tot}' /proc/stat
}

while true; do
  read -r idle1 tot1 <<< "$(cpu_sample)"
  sleep 1
  read -r idle2 tot2 <<< "$(cpu_sample)"
  cpu_pct=$(awk -v i1="$idle1" -v t1="$tot1" -v i2="$idle2" -v t2="$tot2" \
    'BEGIN{d=t2-t1; if (d>0) printf "%.1f", (1-(i2-i1)/d)*100; else print "NA"}')

  temp=$(read_temp)

  freq_khz=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)
  if [ -n "$freq_khz" ]; then freq=$((freq_khz/1000)); else freq="NA"; fi

  # SwapUsed is NOT a field in /proc/meminfo, so compute it as SwapTotal - SwapFree
  mem=$(awk '/^MemTotal/{mt=$2} /^MemAvailable/{ma=$2} /^SwapTotal/{st=$2} /^SwapFree/{sf=$2}
    END{ if (mt>0) printf "%.1f,%d,%d", (1-ma/mt)*100, ma/1024, (st-sf)/1024; else print "NA,NA,NA" }' /proc/meminfo)

  thr=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)
  thr="${thr:-NA}"
  load1=$(cut -d' ' -f1 /proc/loadavg)

  echo "$(date +%s),$(date -u +%Y-%m-%dT%H:%M:%SZ),$temp,$freq,$cpu_pct,$mem,$thr,$load1" >> "$OUT"

  [ "$INTERVAL" -gt 1 ] && sleep $((INTERVAL-1))
done
