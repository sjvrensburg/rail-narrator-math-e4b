#!/usr/bin/env bash
# One line every 30 s, flushed to disk: RAM available, swap, GPU GTT in use, top RSS process.
# After a hard freeze the journal may show nothing; this file shows the trend up to it.
f=${1:-artifacts/memlog.txt}
while true; do
  gtt=$(awk '{printf "%.1f", $1/2^30}' /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1)
  avail=$(awk '/MemAvailable/ {printf "%.1f", $2/2^20}' /proc/meminfo)
  top=$(ps -eo rss=,comm= --sort=-rss | head -1 | awk '{printf "%s %.1fGiB", $2, $1/2^20}')
  echo "$(date +%T) avail ${avail}GiB gtt ${gtt}GiB top ${top}" >> "$f"; sync "$f" 2>/dev/null
  sleep 30
done
