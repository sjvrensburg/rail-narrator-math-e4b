#!/usr/bin/env bash
# Perplexity of GGUFs on the calibration text, a few chunks each (services down, restored on exit).
#   bash scripts/ppl_probe.sh CHUNKS NAME=GGUF [NAME=GGUF ...]
set -uo pipefail
cd "$(dirname "$0")/.."
N=$1; shift
L=artifacts/quant/ppl-probe.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
trap 'CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored: $(systemctl --user list-units "llama-*" --state=active --no-legend | wc -l) active"' EXIT
for kv in "$@"; do
  name=${kv%%=*}; gguf=${kv#*=}
  out=$(~/src/llama.cpp/build-vulkan/bin/llama-perplexity -m "$gguf" -f "${CALIB:-artifacts/quant/calib-r5.txt}" -c 2048 --chunks "$N" -ngl 99 2>&1)
  say "$name: $(echo "$out" | grep -oE "Final estimate: PPL = [0-9.]+" | tail -1)"
done
