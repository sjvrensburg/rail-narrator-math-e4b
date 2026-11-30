#!/usr/bin/env bash
# After round-2 training: merge to GGUF, restore the llama services, serve round 2, gate it.
# If training failed, only restore the services. Logs to artifacts/after_round2.log.
set -uo pipefail
cd "$(dirname "$0")/.."
log=artifacts/train-round2.log
until grep -qE "^exit [0-9]+" "$log"; do sleep 60; done
code=$(grep -oE "^exit [0-9]+" "$log" | tail -1 | cut -d' ' -f2)
echo "$(date +%T) training exit $code"
if [ "$code" != 0 ]; then
  bash ~/Projects/caveowl/restore_servers.sh; echo "$(date +%T) training failed; services restored"; exit 1
fi
ADAPTER=artifacts/adapter-round2/final MERGED=artifacts/merged-r2 NAME=gemma-4-E4B-it-rnmath-r2 \
  bash scripts/merge_and_gguf.sh > artifacts/merge-r2.log 2>&1; m=$?
echo "$(date +%T) merge exit $m"
bash ~/Projects/caveowl/restore_servers.sh
echo "$(date +%T) services restored"
[ $m = 0 ] || exit 1
setsid nohup scripts/serve_e4b.sh "$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r2-Q8_0.gguf" 8303 > artifacts/serve-r2.log 2>&1 &
until curl -sf http://127.0.0.1:8303/health >/dev/null; do sleep 2; done
echo "$(date +%T) round-2 server up on :8303; gating"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus --split eval \
  --endpoint http://127.0.0.1:8303/v1 --model tuned-r2 --workers 4 --report data/out/gate/tuned-r2.jsonl \
  > data/out/gate/tuned-r2.log 2>&1
echo "$(date +%T) gate exit $?"
