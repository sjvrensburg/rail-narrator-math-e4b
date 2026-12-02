#!/usr/bin/env bash
# Plan step 5.1: gate round 5 (Q8_0) on the math-interpret/7 eval export, one server, thinking off on
# all 3,304 eval passages, then thinking on for the 300 meaning passages (eval/meaning300-ids.txt).
# Takes the resident services down for the run and restores them at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-r5}; GGUF=${GGUF:-$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r5-Q8_0.gguf}
L=data/out/gate/v7-$NAME.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
[ -f "$GGUF" ] || { say "no $GGUF"; exit 1; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-gate-$NAME.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1' EXIT
setsid nohup scripts/serve_e4b.sh "$GGUF" 8301 > "artifacts/serve-v7-$NAME.log" 2>&1 &
for i in $(seq 300); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8301/health >/dev/null || { say "server did not come up"; exit 1; }
say "$NAME served; gating thinking off"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval \
  --endpoint http://127.0.0.1:8301/v1 --model "v7-$NAME" --workers 4 \
  --report "data/out/gate/v7-$NAME.jsonl" > "data/out/gate/v7-$NAME.log" 2>&1
say "off gate exit $?: $(grep -E 'would speak' "data/out/gate/v7-$NAME.log" | tr -s ' ')"
say "gating thinking on (300 meaning passages)"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval --ids eval/meaning300-ids.txt --think --max-tokens 1500 \
  --endpoint http://127.0.0.1:8301/v1 --model "v7-${NAME}think" --workers 4 \
  --report "data/out/gate/v7-${NAME}think.jsonl" > "data/out/gate/v7-${NAME}think.log" 2>&1
say "on gate exit $?: $(grep -E 'would speak' "data/out/gate/v7-${NAME}think.log" | tr -s ' ')"
