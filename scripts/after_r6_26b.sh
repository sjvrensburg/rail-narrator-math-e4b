#!/usr/bin/env bash
# Round 6 (math-interpret/8), 26B-A4B, after its HF job: fetch the adapter, merge (PEFT, fused-expert layout), BF16 + Q8_0 GGUF,
# imatrix on /8 training conversations rendered with the 26B template (from the Q8_0 file: BF16 misbehaves on this GPU for the 26B,
# PPL guard < 30; on the /8 text it is ~23 for every model, the stock 26B is far higher, see the experiment log), Q4_K_M, then gate on the 300 meaning passages: r6-26b Q4_K_M and stock 26B Q8_0, one server at a time.
# Services down for the run, restored on exit. Needs the operator's go-ahead (granted for the 2026-12-10 session).
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=${REPO:-stefanj0/rnmath-round6-26b-adapter}
AD=artifacts/adapter-26b-r6/final; BASE=artifacts/base/gemma-4-26B-A4B-it; MERGED=artifacts/merged-26b-r6
N=gemma-4-26B-A4B-rnmath-r6; BF16=artifacts/gguf/$N-BF16.gguf; Q8=artifacts/gguf/$N-Q8_0.gguf; Q4=artifacts/gguf/$N-Q4_K_M-imat.gguf
IMAT=artifacts/quant/imatrix-26b-r6.gguf; CAL=artifacts/quant/calib-r6-26b.txt
MM=$HOME/models/gemma4-26b-a4b/mmproj-BF16.gguf; STOCK=$HOME/models/gemma4-26b-a4b/gemma-4-26B-A4B-it-Q8_0.gguf
LL=$HOME/src/llama.cpp/build-vulkan/bin
L=data/out/gate/v8-26b.run.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
[ -f "$AD/adapter_model.safetensors" ] || { mkdir -p "$AD"; ~/.local/bin/obsidian-keys run HF_TOKEN -- hf download "$REPO" --local-dir "$AD" || { say "fetch failed"; exit 1; }; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
bash scripts/memlog.sh artifacts/memlog-r6-26b.txt & MEM=$!
trap 'kill $MEM 2>/dev/null; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored"' EXIT
if [ ! -f "$Q8" ]; then
say "merge"
.venv/bin/python scripts/merge_lora.py --base "$BASE" --adapter "$AD" --out "$MERGED" >> artifacts/merge-26b-r6.log 2>&1 || { say "merge failed"; exit 1; }
say "convert"
.venv/bin/python ~/src/llama.cpp/convert_hf_to_gguf.py "$MERGED" --outtype bf16 --outfile "$BF16" >> artifacts/merge-26b-r6.log 2>&1 || { say "convert failed"; exit 1; }
"$LL/llama-quantize" "$BF16" "$Q8" Q8_0 > artifacts/quant/quantize-26b-r6-q8.log 2>&1 || { say "q8 failed"; exit 1; }
say "gguf ready: $(stat -c %s "$Q8") bytes Q8_0"
fi
if [ ! -f "$IMAT" ]; then
.venv/bin/python scripts/make_calib.py data/out/targets-round6.jsonl "$CAL" 1300 "$BASE" || { say "calib failed"; exit 1; }
"$LL/llama-imatrix" -m "$Q8" -f "$CAL" -o "$IMAT" -ngl 99 -c 2048 --chunks 100 > artifacts/quant/imatrix-26b-r6.log 2>&1 || { say "imatrix failed"; exit 1; }
fi
ppl=$(grep -oE "Final estimate: PPL = [0-9.]+" artifacts/quant/imatrix-26b-r6.log | grep -oE "[0-9.]+$"); say "calibration PPL ${ppl:-unknown}"
awk -v p="${ppl:-999}" 'BEGIN { exit !(p < 30) }' || { say "PPL too high; not quantising"; exit 1; }
"$LL/llama-quantize" --imatrix "$IMAT" "$BF16" "$Q4" Q4_K_M > artifacts/quant/quantize-26b-r6-q4km.log 2>&1 || { say "q4 failed"; exit 1; }
say "quantize ok: $(stat -c %s "$Q4") bytes"
gate() {  # GGUF NAME
  MMPROJ="$MM" setsid nohup scripts/serve_e4b.sh "$1" 8301 > "artifacts/serve-v8-$2.log" 2>&1 &
  for i in $(seq 450); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
  curl -sf http://127.0.0.1:8301/health >/dev/null || { say "$2: server did not come up"; return 1; }
  PYTHONUNBUFFERED=1 .venv/bin/python eval/gate.py --root data/out/corpus-v8 --split eval --ids eval/meaning300-ids.txt \
    --endpoint http://127.0.0.1:8301/v1 --model "v8-$2" --workers 4 --report "data/out/gate/v8-$2.jsonl" > "data/out/gate/v8-$2.log" 2>&1
  say "$2 gate exit $?: $(grep -E 'would speak' "data/out/gate/v8-$2.log" | tr -s ' ')"
  pid=$(port_pid 8301); [ -n "$pid" ] && kill "$pid"; sleep 8
}
gate "$PWD/$Q4" r6-26b-q4-300
gate "$STOCK" stock-26b-300
say "done"
