#!/usr/bin/env bash
# Round 3 under math-interpret/6 (rail-narrator#104), unattended. After the student pass: re-judge its
# answers with the v6 validator, teacher repairs with the v6 repair request (symbol filter), build the
# set, train from round 2 (resident services already down), merge, gate round 3, round 2 and stock
# side by side with the v6 validator (v6 baselines), then restore the services. Stages: artifacts/round3.log.
set -uo pipefail
cd "$(dirname "$0")/.."
L=artifacts/round3.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
until grep -q "^exit" data/out/onpolicy/student-r2.log; do sleep 60; done
say "student pass done: $(grep -E '^done' data/out/onpolicy/student-r2.log)"
.venv/bin/python scripts/rejudge.py data/out/onpolicy/student-r2.jsonl data/out/onpolicy/student-r2-v6.jsonl >> "$L" 2>&1
say "re-judged with v6: $(tail -1 "$L")"
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py repair \
  data/out/onpolicy/student-r2-v6.jsonl data/out/onpolicy-repairs-r2.jsonl --root data/out/corpus \
  --student-model r2 --thinking high --guidance config/teacher-guidance/c-scoped.md --workers 8 \
  > data/out/onpolicy/repair-r2-v6.log 2>&1; rc=$?
say "teacher repairs exit $rc: $(grep 'kept .* of' data/out/onpolicy/repair-r2-v6.log | tail -1 | cut -c1-160)"
[ $rc = 0 ] || exit 1
.venv/bin/python scripts/make_repair_set.py --extra data/out/onpolicy-repairs-r2.jsonl --out data/out/targets-round3.jsonl >> "$L" 2>&1 \
  || { say "set build failed"; exit 1; }
say "set: $(grep -E 'repair-exchange rows' "$L" | tail -1)"
pid=$(port_pid 8303); [ -n "$pid" ] && kill "$pid"; sleep 3
# The resident services stay down for the whole round (operator, 2026-11-30, after a hard freeze
# with them up); they are restored only at the very end.
say "training round 3 (resident services down)"
scripts/run_logged.sh artifacts/train-round3.log artifacts/train-round3_gtt.txt \
  ~/venvs/unsloth-probe/bin/python train/train_unsloth.py --config config/train-round3.toml
code=$(grep -oE "^exit [0-9]+" artifacts/train-round3.log | tail -1 | cut -d' ' -f2); say "training exit $code"
if [ "$code" != 0 ]; then say "training failed; resident services left down (restore_servers.sh)"; exit 1; fi
ADAPTER=artifacts/adapter-round3/final MERGED=artifacts/merged-r3 NAME=gemma-4-E4B-it-rnmath-r3 \
  bash scripts/merge_and_gguf.sh > artifacts/merge-r3.log 2>&1; m=$?; say "merge exit $m"
[ $m = 0 ] || exit 1
declare -A MODEL=([r3]="$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r3-Q8_0.gguf" [r2]="$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r2-Q8_0.gguf" [stock]="$HOME/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf")
declare -A PORT=([r3]=8305 [r2]=8303 [stock]=8301)
for k in r3 r2 stock; do setsid nohup scripts/serve_e4b.sh "${MODEL[$k]}" "${PORT[$k]}" > "artifacts/serve-v6-$k.log" 2>&1 & done
for k in r3 r2 stock; do until curl -sf "http://127.0.0.1:${PORT[$k]}/health" >/dev/null; do sleep 2; done; done
say "r3, r2, stock served; gating all three with the v6 validator"
gates=()
for k in r3 r2 stock; do
  PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus --split eval --endpoint "http://127.0.0.1:${PORT[$k]}/v1" \
    --model "v6-$k" --workers 4 --report "data/out/gate/v6-$k.jsonl" > "data/out/gate/v6-$k.log" 2>&1 &
  gates+=($!)
done
# Wait for the gates only: a bare `wait` also waits for the servers started above, which never exit.
wait "${gates[@]}"
for k in r3 r2 stock; do pid=$(port_pid "${PORT[$k]}"); [ -n "$pid" ] && kill "$pid"; done
bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1
say "gate exit 0 (gate servers stopped, resident services restored): $(for k in r3 r2 stock; do echo -n "$k $(grep -E 'would speak' data/out/gate/v6-$k.log | tr -s ' '); "; done)"
