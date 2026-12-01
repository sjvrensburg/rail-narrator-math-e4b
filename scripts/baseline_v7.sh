#!/usr/bin/env bash
# Plan step 2.2 (docs/plan-after-109.md): gate the stock model and round 2 on the math-interpret/7
# eval export (data/out/corpus-v7), ONE llama-server at a time (three at once faulted on Vulkan,
# 2026-12-01). Takes the resident services down for the run and restores them at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/out/gate/v7-baseline.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-gate-v7.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1' EXIT
declare -A MODEL=([stock]="$HOME/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf" [r2]="$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r2-Q8_0.gguf")
PORT=8301
for k in stock r2; do
  setsid nohup scripts/serve_e4b.sh "${MODEL[$k]}" $PORT > "artifacts/serve-v7-$k.log" 2>&1 &
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do sleep 2; done
  say "$k served; gating"
  PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval \
    --endpoint "http://127.0.0.1:$PORT/v1" --model "v7-$k" --workers 4 \
    --report "data/out/gate/v7-$k.jsonl" > "data/out/gate/v7-$k.log" 2>&1
  say "$k gate exit $?: $(grep -E 'would speak' "data/out/gate/v7-$k.log" | tr -s ' ')"
  pid=$(port_pid $PORT); [ -n "$pid" ] && kill "$pid"; sleep 5
done
say "done; services restored on exit"
