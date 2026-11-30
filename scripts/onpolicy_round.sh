#!/usr/bin/env bash
# One unattended on-policy round N, from round N-1's model:
#   serve N-1 -> student pass on TRAIN -> teacher repairs (symbol filter) -> build the set from every
#   on-policy repair file so far + replay -> free the GPU -> train from N-1's adapter -> merge ->
#   restore services -> serve N -> gate on EVAL.  Usage: scripts/onpolicy_round.sh 4
# Stages go to artifacts/round$N.log. Stops (services restored) on any failure.
set -uo pipefail
cd "$(dirname "$0")/.."
N=$1; P=$((N - 1)); L=artifacts/round$N.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
for port in 8303 8305; do pid=$(port_pid $port); [ -n "$pid" ] && kill "$pid"; done; sleep 3
CTX=65536 NP=8 setsid nohup scripts/serve_e4b.sh "$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r$P-Q8_0.gguf" 8303 \
  > "artifacts/serve-r$P-onpolicy.log" 2>&1 &
until curl -sf http://127.0.0.1:8303/health >/dev/null; do sleep 2; done; say "round $P served on :8303; student pass"
PYTHONUNBUFFERED=1 .venv/bin/python scripts/student_pass.py data/out/corpus --endpoint http://127.0.0.1:8303/v1 \
  --model "r$P" --out "data/out/onpolicy/student-r$P.jsonl" --workers 8 > "data/out/onpolicy/student-r$P.log" 2>&1
say "student pass: $(tail -1 data/out/onpolicy/student-r$P.log)"
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py repair \
  "data/out/onpolicy/student-r$P.jsonl" "data/out/onpolicy-repairs-r$P.jsonl" --root data/out/corpus \
  --student-model "r$P" --thinking high --guidance config/teacher-guidance/c-scoped.md --workers 8 \
  > "data/out/onpolicy/repair-r$P.log" 2>&1; rc=$?
say "teacher repairs exit $rc: $(grep 'kept .* of' data/out/onpolicy/repair-r$P.log | tail -1 | cut -c1-120)"
[ $rc = 0 ] || exit 1
extras=(); for f in data/out/onpolicy-repairs-r*.jsonl; do extras+=(--extra "$f"); done
.venv/bin/python scripts/make_repair_set.py --no-src-repairs "${extras[@]}" --out "data/out/targets-round$N.jsonl" >> "$L" 2>&1 \
  || { say "set build failed"; exit 1; }
sed -e "s#^init_adapter = .*#init_adapter = \"artifacts/adapter-round$P/final\"   \# ROUND $N: start from round $P#" \
    -e "s#^train_path = .*#train_path = \"data/out/targets-round$N.jsonl\"   \# ROUND $N#" \
    -e "s#^output_dir = .*#output_dir = \"artifacts/adapter-round$N\"   \# ROUND $N#" \
    -e "1i # ROUND $N (on-policy, scripts/onpolicy_round.sh): from round $P on on-policy repairs + replay. Generated from train-round3.toml." \
    config/train-round3.toml > "config/train-round$N.toml"
pid=$(port_pid 8303); [ -n "$pid" ] && kill "$pid"; sleep 3
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1; say "services down; training round $N"
scripts/run_logged.sh "artifacts/train-round$N.log" "artifacts/train-round${N}_gtt.txt" \
  ~/venvs/unsloth-probe/bin/python train/train_unsloth.py --config "config/train-round$N.toml"
code=$(grep -oE "^exit [0-9]+" "artifacts/train-round$N.log" | tail -1 | cut -d' ' -f2); say "training exit $code"
if [ "$code" != 0 ]; then bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored after failure"; exit 1; fi
ADAPTER="artifacts/adapter-round$N/final" MERGED="artifacts/merged-r$N" NAME="gemma-4-E4B-it-rnmath-r$N" \
  bash scripts/merge_and_gguf.sh > "artifacts/merge-r$N.log" 2>&1; m=$?; say "merge exit $m"
bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored"
[ $m = 0 ] || exit 1
setsid nohup scripts/serve_e4b.sh "$PWD/artifacts/gguf/gemma-4-E4B-it-rnmath-r$N-Q8_0.gguf" 8305 > "artifacts/serve-r$N.log" 2>&1 &
until curl -sf http://127.0.0.1:8305/health >/dev/null; do sleep 2; done; say "round $N served on :8305; gating"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus --split eval --endpoint http://127.0.0.1:8305/v1 \
  --model "tuned-r$N" --workers 4 --report "data/out/gate/tuned-r$N.jsonl" > "data/out/gate/tuned-r$N.log" 2>&1
say "gate exit $?"
