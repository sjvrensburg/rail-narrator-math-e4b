#!/usr/bin/env bash
# usage: run_logged.sh <log> <gtt-log> <command...>   runs the command, logs GTT every 15 s by PID
log=$1; gtt=$2; shift 2
: > "$gtt"
PYTHONUNBUFFERED=1 "$@" > "$log" 2>&1 &   # unbuffered: loss lines reach the log as they happen
pid=$!
while kill -0 $pid 2>/dev/null; do
  echo "$(date +%T) $(awk '{printf "%.1f", $1/2^30}' /sys/class/drm/card*/device/mem_info_gtt_used | head -1) GiB" >> "$gtt"
  sleep 15
done
wait $pid; echo "exit $?" >> "$log"
