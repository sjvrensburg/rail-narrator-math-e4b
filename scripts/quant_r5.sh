#!/usr/bin/env bash
# Plan step 6.1: round 5 as Q4_K_M with an importance matrix computed on training conversations
# (scripts/make_calib.py), then gate it on the 300 meaning passages (thinking off). Services down for
# the run, restored at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/out/gate/v7-r5-q4.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
LL=$HOME/src/llama.cpp/build-vulkan/bin
BF16=artifacts/gguf/gemma-4-E4B-it-rnmath-r5-BF16.gguf
IMAT=artifacts/quant/imatrix-r5.gguf
Q4=artifacts/gguf/gemma-4-E4B-it-rnmath-r5-Q4_K_M-imat.gguf
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-quant-r5.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1' EXIT
say "imatrix"
"$LL/llama-imatrix" -m "$BF16" -f artifacts/quant/calib-r5.txt -o "$IMAT" -ngl 99 -c 2048 --chunks 150 > artifacts/quant/imatrix-r5.log 2>&1
say "imatrix exit $?"
[ -f "$IMAT" ] || { say "no imatrix"; exit 1; }
"$LL/llama-quantize" --imatrix "$IMAT" "$BF16" "$Q4" Q4_K_M > artifacts/quant/quantize-r5-q4km.log 2>&1
say "quantize exit $?: $(ls -la "$Q4" | awk '{print $5}') bytes"
setsid nohup scripts/serve_e4b.sh "$PWD/$Q4" 8301 > artifacts/serve-v7-r5-q4.log 2>&1 &
for i in $(seq 300); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8301/health >/dev/null || { say "server did not come up"; exit 1; }
say "q4 served; gating the 300 meaning passages"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval --ids eval/meaning300-ids.txt \
  --endpoint http://127.0.0.1:8301/v1 --model v7-r5-q4 --workers 4 --report data/out/gate/v7-r5-q4.jsonl > data/out/gate/v7-r5-q4.log 2>&1
say "q4 gate exit $?: $(grep -E 'would speak' data/out/gate/v7-r5-q4.log | tr -s ' ')"
