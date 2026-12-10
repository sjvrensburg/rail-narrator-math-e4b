#!/usr/bin/env bash
# Stock Gemma-4-E4B-it Q8_0 on the 300 meaning passages under math-interpret/8 (one server, services down for the run).
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/out/gate/v8.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
trap 'pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored"' EXIT
setsid nohup scripts/serve_e4b.sh "$HOME/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf" 8301 > artifacts/serve-v8-stock-300.log 2>&1 &
for i in $(seq 300); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8301/health >/dev/null || { say "stock: server did not come up"; exit 1; }
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v8 --split eval --ids eval/meaning300-ids.txt \
  --endpoint http://127.0.0.1:8301/v1 --model v8-stock-300 --workers 4 --report data/out/gate/v8-stock-300.jsonl > data/out/gate/v8-stock-300.log 2>&1
say "stock-300 gate exit $?: $(grep -E 'would speak' data/out/gate/v8-stock-300.log | tr -s ' ')"
