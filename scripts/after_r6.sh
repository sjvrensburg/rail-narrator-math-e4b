#!/usr/bin/env bash
# Round 6 (math-interpret/8), E4B, after the HF job: fetch the adapter, merge, BF16 + Q8_0 GGUF, importance
# matrix on /8 training conversations, Q4_K_M, then gate on the /8 export with ONE server at a time.
# Stages: STAGE=fetch|merge|quant|gate (default all). Needs the operator's go-ahead (merge, serve).
# The llama services are taken down for merge-quant-gate and restored on exit (CHECK_GPU=0 if it misfires).
#   gate A: tuned r6 Q4_K_M on all 3,304 eval passages   (the shipped file)
#   gate B: the 300 meaning passages for r6 Q8_0, the stock E4B Q8_0, and round 5 Q4_K_M, all under /8
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE=${STAGE:-all}; REPO=${REPO:-stefanj0/rnmath-round6-adapter}
AD=artifacts/adapter-round6/final; NAME=gemma-4-E4B-it-rnmath-r6
L=data/out/gate/v8.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
LL=$HOME/src/llama.cpp/build-vulkan/bin
BF16=artifacts/gguf/$NAME-BF16.gguf; Q8=artifacts/gguf/$NAME-Q8_0.gguf
IMAT=artifacts/quant/imatrix-r6.gguf; Q4=artifacts/gguf/$NAME-Q4_K_M-imat.gguf
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

if want fetch; then
  mkdir -p "$AD"; ~/.local/bin/obsidian-keys run HF_TOKEN -- hf download "$REPO" --local-dir "$AD" || exit 1
fi
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-r6.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored"' EXIT

if want merge; then
  say "merge + GGUF"
  ADAPTER=$AD MERGED=artifacts/merged-r6 NAME=$NAME bash scripts/merge_and_gguf.sh > artifacts/merge-r6.log 2>&1 || { say "merge failed"; exit 1; }
fi
if want quant; then
  say "calibration + imatrix"
  .venv/bin/python scripts/make_calib.py data/out/targets-round6.jsonl artifacts/quant/calib-r6.txt || exit 1
  "$LL/llama-imatrix" -m "$BF16" -f artifacts/quant/calib-r6.txt -o "$IMAT" -ngl 99 -c 2048 --chunks 100 > artifacts/quant/imatrix-r6.log 2>&1
  "$LL/llama-quantize" --imatrix "$IMAT" "$BF16" "$Q4" Q4_K_M > artifacts/quant/quantize-r6-q4km.log 2>&1
  say "quantize exit $?: $(ls -la "$Q4" | awk '{print $5}') bytes"
fi

serve_and_gate() {  # GGUF NAME [extra gate args]
  local gguf=$1 n=$2; shift 2
  case "$gguf" in /*) g=$gguf;; *) g=$PWD/$gguf;; esac; setsid nohup scripts/serve_e4b.sh "$g" 8301 > "artifacts/serve-v8-$n.log" 2>&1 &
  for i in $(seq 300); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
  curl -sf http://127.0.0.1:8301/health >/dev/null || { say "$n: server did not come up"; return 1; }
  PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v8 --split eval "$@" \
    --endpoint http://127.0.0.1:8301/v1 --model "v8-$n" --workers 4 --report "data/out/gate/v8-$n.jsonl" > "data/out/gate/v8-$n.log" 2>&1
  say "$n gate exit $?: $(grep -E 'would speak' "data/out/gate/v8-$n.log" | tr -s ' ')"
  pid=$(port_pid 8301); [ -n "$pid" ] && kill "$pid"; sleep 5
}
if want gate; then
  serve_and_gate "$Q4" r6-q4 || true
  serve_and_gate "$Q8" r6-q8-300 --ids eval/meaning300-ids.txt || true
  serve_and_gate "$HOME/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf" stock-300 --ids eval/meaning300-ids.txt || true
  serve_and_gate artifacts/gguf/gemma-4-E4B-it-rnmath-r5-Q4_K_M-imat.gguf r5-q4-300 --ids eval/meaning300-ids.txt || true
fi
say "done"
