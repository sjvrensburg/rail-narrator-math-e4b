#!/usr/bin/env bash
# Size probe (operator, 2026-12-01): gate the STOCK Gemma-4-26B-A4B-it (Q8_0, unsloth GGUF @ c099eb4)
# on the math-interpret/7 eval export, for a meaning check against stock E4B, round 2 and DeepSeek.
# One server; takes the resident services down for the run and restores them at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/out/gate/v7-26b.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
M=$HOME/models/gemma4-26b-a4b
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-gate-26b.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1' EXIT
MMPROJ=$M/mmproj-BF16.gguf setsid nohup scripts/serve_e4b.sh "$M/gemma-4-26B-A4B-it-Q8_0.gguf" 8301 > artifacts/serve-v7-26b.log 2>&1 &
for i in $(seq 300); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8301/health >/dev/null || { say "server did not come up"; exit 1; }
say "26b served; gating"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval \
  --endpoint http://127.0.0.1:8301/v1 --model v7-26b --workers 4 \
  --report data/out/gate/v7-26b.jsonl > data/out/gate/v7-26b.log 2>&1
say "26b gate exit $?: $(grep -E 'would speak' data/out/gate/v7-26b.log | tr -s ' ')"
