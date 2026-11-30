#!/usr/bin/env bash
# Round 3, unattended: wait for the on-policy repairs, build the set, free the GPU, train from
# round 2, merge, restore the services, serve and gate. Stages are logged to artifacts/round3.log.
set -uo pipefail
cd "$(dirname "$0")/.."
L=artifacts/round3.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
until grep -qE "done$|stopping" data/out/onpolicy/repair-loop.log; do sleep 60; done
grep -q stopping data/out/onpolicy/repair-loop.log && { say "repair loop stopped early (balance?): not training"; exit 1; }
say "repairs done: $(wc -l < data/out/onpolicy-repairs-r2.jsonl) on-policy rows"
.venv/bin/python scripts/make_repair_set.py --extra data/out/onpolicy-repairs-r2.jsonl --out data/out/targets-round3.jsonl >> "$L" 2>&1 || { say "set build failed"; exit 1; }
pid=$(ss -ltnp | grep ":8303 " | grep -oE 'pid=[0-9]+' | cut -d= -f2); [ -n "$pid" ] && kill "$pid"
sleep 3; bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1; say "services down"
say "training round 3"
scripts/run_logged.sh artifacts/train-round3.log artifacts/train-round3_gtt.txt \
  ~/venvs/unsloth-probe/bin/python train/train_unsloth.py --config config/train-round3.toml
code=$(grep -oE "^exit [0-9]+" artifacts/train-round3.log | tail -1 | cut -d' ' -f2); say "training exit $code"
if [ "$code" != 0 ]; then bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored after failure"; exit 1; fi
ADAPTER=artifacts/adapter-round3/final MERGED=artifacts/merged-r3 NAME=gemma-4-E4B-it-rnmath-r3 \
  bash scripts/merge_and_gguf.sh > artifacts/merge-r3.log 2>&1; m=$?; say "merge exit $m"
bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored"
[ $m = 0 ] || exit 1
setsid nohup scripts/serve_e4b.sh "$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r3-Q8_0.gguf" 8305 > artifacts/serve-r3.log 2>&1 &
until curl -sf http://127.0.0.1:8305/health >/dev/null; do sleep 2; done; say "round-3 server up on :8305; gating"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus --split eval --endpoint http://127.0.0.1:8305/v1 \
  --model tuned-r3 --workers 4 --report data/out/gate/tuned-r3.jsonl > data/out/gate/tuned-r3.log 2>&1
say "gate exit $?"
