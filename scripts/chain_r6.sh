#!/usr/bin/env bash
# Wait for the round 6 HF job; if it completes, run scripts/after_r6.sh (merge, quant, gates). Stops on any other end.
cd "$(dirname "$0")/.."
J=stefanj0/6b19abf2521aa6716e04c5f6
while true; do
  s=$(~/.local/bin/obsidian-keys run HF_TOKEN -- hf jobs inspect $J 2>&1 | grep -o "'stage': '[A-Z_]*'" | head -1)
  echo "$(date +%T) $s"
  case "$s" in
    *COMPLETED*) break;;
    *ERROR*|*CANCEL*|*DELETED*|*TIMEOUT*) echo "job ended: $s; not running after_r6"; exit 2;;
  esac
  sleep 600
done
bash scripts/after_r6.sh
