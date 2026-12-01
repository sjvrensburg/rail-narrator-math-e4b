#!/usr/bin/env bash
# Thinking model 1, unattended, after round 3's v6 gate: pick the start adapter (round 3 unless round 2
# scored higher after repair), stop the resident services, train on targets-think1, merge, check the
# server returns the thinking apart from the answer, gate thinking on and off, restore the services.
set -uo pipefail
cd "$(dirname "$0")/.."
L=artifacts/think1.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
until grep -q "gate exit" artifacts/round3.log 2>/dev/null; do sleep 120; done
rate() { grep -E "would speak" "data/out/gate/v6-$1.log" | grep -oE "[0-9.]+%" | head -1 | tr -d %; }
r3=$(rate r3); r2=$(rate r2); start=round3
if [ -n "$r2" ] && [ -n "$r3" ] && awk "BEGIN{exit !($r2 > $r3)}"; then start=round2; fi
sed -i "s#^init_adapter = .*#init_adapter = \"artifacts/adapter-$start/final\"   \# THINK 1: chosen by think1_chain.sh (v6 after repair: r3 $r3%, r2 $r2%)#" config/train-think1.toml
say "start from $start (v6 after repair: r3 $r3%, r2 $r2%)"
sleep 60  # let round 3's chain finish restoring the services before stopping them again
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1; say "resident services down; training think1"
scripts/run_logged.sh artifacts/train-think1.log artifacts/train-think1_gtt.txt \
  ~/venvs/unsloth-probe/bin/python train/train_unsloth.py --config config/train-think1.toml
code=$(grep -oE "^exit [0-9]+" artifacts/train-think1.log | tail -1 | cut -d' ' -f2); say "training exit $code"
[ "$code" = 0 ] || { say "training failed; services left down (restore_servers.sh)"; exit 1; }
ADAPTER=artifacts/adapter-think1/final MERGED=artifacts/merged-think1 NAME=gemma-4-E4B-it-rnmath-think1 \
  bash scripts/merge_and_gguf.sh > artifacts/merge-think1.log 2>&1; m=$?; say "merge exit $m"
[ $m = 0 ] || exit 1
setsid nohup scripts/serve_e4b.sh "$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-think1-Q8_0.gguf" 8306 > artifacts/serve-think1.log 2>&1 &
until curl -sf http://127.0.0.1:8306/health >/dev/null; do sleep 2; done
# The thinking must come back apart from the answer, or every thinking-on answer would carry it.
.venv/bin/python - >> "$L" 2>&1 <<'PY'
import json, sys
sys.path[:0] = ["eval", "scripts", "src"]
from gate import ask_full
from teacher import _messages
from pathlib import Path
rec = json.loads(open("data/out/compare/passages.jsonl").readline())
r = ask_full("http://127.0.0.1:8306/v1", "think1", _messages(rec, Path("data/out/compare")), 900, think=True)
leak = any(m in r["content"] for m in ("<|channel>", "<channel|>", "thought\n"))
print("SPLIT-CHECK", "LEAK" if leak else "ok", "| reasoning:", r["reasoning"][:160].replace("\n", " "),
      "| content:", r["content"][:160].replace("\n", " "))
PY
say "$(grep SPLIT-CHECK "$L" | tail -1 | cut -c1-200)"
grep -q "SPLIT-CHECK ok" "$L" || { say "thinking not split from the answer: not gating (fix llama-server --reasoning-format)"; exit 1; }
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus --split eval --endpoint http://127.0.0.1:8306/v1 \
  --model think1-on --think --max-tokens 900 --workers 4 --report data/out/gate/v6-think1-on.jsonl > data/out/gate/v6-think1-on.log 2>&1 &
g1=$!
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus --split eval --endpoint http://127.0.0.1:8306/v1 \
  --model think1-off --workers 4 --report data/out/gate/v6-think1-off.jsonl > data/out/gate/v6-think1-off.log 2>&1 &
g2=$!
wait "$g1" "$g2"  # not a bare wait: that would also wait for the server started above
pid=$(port_pid 8306); [ -n "$pid" ] && kill "$pid"
bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1
say "gate exit 0: on $(grep -E 'would speak' data/out/gate/v6-think1-on.log | tr -s ' ') | off $(grep -E 'would speak' data/out/gate/v6-think1-off.log | tr -s ' ') | services restored"
