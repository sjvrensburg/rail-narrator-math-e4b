#!/usr/bin/env bash
# Q4_K_M with an importance matrix on training conversations (scripts/make_calib.py), then the 300-passage gate.
# Services down for the run, restored on exit.   bash scripts/quant_size.sh BF16.gguf MMPROJ NAME [CHUNKS]
set -uo pipefail
cd "$(dirname "$0")/.."
BF16=$1; MMPROJ=$2; NAME=$3; CHUNKS=${4:-100}
L=data/out/gate/v7-$NAME-q4.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
LL=$HOME/src/llama.cpp/build-vulkan/bin
IMAT=artifacts/quant/imatrix-$NAME.gguf; Q4=${BF16%-BF16.gguf}-Q4_K_M-imat.gguf
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-quant-$NAME.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored: $(systemctl --user list-units "llama-*" --state=active --no-legend | wc -l) active"' EXIT
say "imatrix ($CHUNKS chunks)"
# The matrix is computed on IMAT_SRC (default: the BF16 file; set the Q8_0 file when BF16 misbehaves on this GPU:
# the 26B reported perplexity > 100 on the calibration text from BF16, ~10 expected) and refused if the perplexity is off.
"$LL/llama-imatrix" -m "${IMAT_SRC:-$BF16}" -f "${CALIB:-artifacts/quant/calib-r5.txt}" -o "$IMAT" -ngl 99 -c 2048 --chunks "$CHUNKS" > "artifacts/quant/imatrix-$NAME.log" 2>&1
rc=$?; say "imatrix exit $rc"; [ $rc = 0 ] && [ -f "$IMAT" ] || { say "no imatrix"; exit 1; }
ppl=$(grep -oE "Final estimate: PPL = [0-9.]+" "artifacts/quant/imatrix-$NAME.log" | grep -oE "[0-9.]+$")
say "calibration PPL ${ppl:-unknown}"
awk -v p="${ppl:-999}" 'BEGIN { exit !(p < 30) }' || { say "PPL too high: the activations are suspect, not quantising"; exit 1; }
"$LL/llama-quantize" --imatrix "$IMAT" "$BF16" "$Q4" Q4_K_M > "artifacts/quant/quantize-$NAME-q4km.log" 2>&1
say "quantize exit $?: $(stat -c %s "$Q4") bytes"
MMPROJ="$MMPROJ" setsid nohup scripts/serve_e4b.sh "$PWD/$Q4" 8301 > "artifacts/serve-v7-$NAME-q4.log" 2>&1 &
for i in $(seq 450); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8301/health >/dev/null || { say "server did not come up"; exit 1; }
say "q4 served; gating the 300 meaning passages"
PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v7 --split eval --ids eval/meaning300-ids.txt \
  --endpoint http://127.0.0.1:8301/v1 --model "v7-$NAME-q4" --workers 4 --report "data/out/gate/v7-$NAME-q4.jsonl" > "data/out/gate/v7-$NAME-q4.log" 2>&1
say "q4 gate exit $?: $(grep -E 'would speak' "data/out/gate/v7-$NAME-q4.log" | tr -s ' ')"
