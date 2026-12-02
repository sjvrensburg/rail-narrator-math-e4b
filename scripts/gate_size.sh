#!/usr/bin/env bash
# Size study: gate one GGUF on the 300 meaning passages (thinking off), one server, services down for the run
# and restored on exit (success or not).   bash scripts/gate_size.sh GGUF MMPROJ NAME
set -uo pipefail
cd "$(dirname "$0")/.."
GGUF=$1; MMPROJ=$2; NAME=$3
L=data/out/gate/v7-$NAME.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
[ -f "$GGUF" ] && [ -f "$MMPROJ" ] || { say "missing $GGUF or $MMPROJ"; exit 1; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-gate-$NAME.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored: $(systemctl --user list-units "llama-*" --state=active --no-legend | wc -l) active"' EXIT
MMPROJ="$MMPROJ" setsid nohup scripts/serve_e4b.sh "$GGUF" 8301 > "artifacts/serve-v7-$NAME.log" 2>&1 &
for i in $(seq 450); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8301/health >/dev/null || { say "server did not come up"; exit 1; }
say "$NAME served; gating the 300 meaning passages"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval --ids eval/meaning300-ids.txt \
  --endpoint http://127.0.0.1:8301/v1 --model "v7-$NAME" --workers 4 --report "data/out/gate/v7-$NAME.jsonl" > "data/out/gate/v7-$NAME.log" 2>&1
say "gate exit $?: $(grep -E 'would speak' "data/out/gate/v7-$NAME.log" | tr -s ' ')"
