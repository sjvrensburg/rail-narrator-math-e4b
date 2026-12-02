#!/usr/bin/env bash
# Serve a Gemma-4-E4B GGUF with the stock mmproj for eval/gate.py, in the foreground.
#   bash scripts/serve_e4b.sh <model.gguf> <port>     (MMPROJ=... for another Gemma 4 variant)
# Stock Vulkan build (the ROCm trees compute garbage on this GPU, per cavegemma-e4b). Images go
# through the stock mmproj: the LoRA touched only the text decoder, so it matches the tuned model.
set -euo pipefail
MODEL=$1; PORT=$2
LLAMA="${LLAMA:-$HOME/src/llama.cpp}"
exec "$LLAMA/build-vulkan/bin/llama-server" \
  --model "$MODEL" --mmproj "${MMPROJ:-$HOME/models/gemma4-e4b/mmproj-gemma-4-E4B-it-BF16.gguf}" \
  --n-gpu-layers "${NGL:-999}" --flash-attn on --ctx-size "${CTX:-32768}" --parallel "${NP:-4}" \
  --jinja --host 127.0.0.1 --port "$PORT" ${EXTRA_ARGS:-}
