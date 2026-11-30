#!/usr/bin/env bash
# Merge the trained LoRA into Gemma-4-E4B-it and produce a Q8_0 GGUF for llama-server.
# Copied from cavegemma-e4b/scripts/merge_and_gguf.sh; only the default paths and name differ.
# Run: bash scripts/merge_and_gguf.sh            (from the repo root; NOT run by the setup)
#
# Pipeline: adapter + base -> merged HF checkpoint (bf16) -> bf16 GGUF -> Q8_0 GGUF.
#
# Why these tools:
#   - convert_hf_to_gguf.py from ~/src/llama.cpp (b10969 on 2026-10-11, which registers
#     Gemma4ForConditionalGeneration). Run with THIS project's venv: it already has
#     transformers 5.x (Gemma 4 needs it) and torch; a --vocab-only conversion of the
#     E4B tokenizer was checked to work from it on 2026-10-11.
#   - llama-quantize from build-vulkan: quantization runs on the CPU, so the backend is
#     irrelevant to the result, but build-vulkan is the tree this box trusts (the ROCm trees
#     compute garbage on this GPU: halo-prep pitfall #24). Keep it on the stock tree.
#   - Q8_0, matching the stock ~/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf, so the eval
#     gate compares fine-tune against base at the same quantization.
#   - bf16 intermediate rather than --outtype q8_0 in the converter: llama-quantize is the
#     path the stock GGUFs on this box went through, and the bf16 file is a reusable source
#     for any other quant later.
#
# The vision/audio projector is NOT rebuilt: LoRA only touched the text decoder, so the
# existing ~/models/gemma4-e4b/mmproj-gemma-4-E4B-it-BF16.gguf still matches the towers.
#
# This script installs nothing into ~/models and touches no systemd unit.
set -euo pipefail

cd "$(dirname "$0")/.."

BASE="${BASE:-artifacts/base/gemma-4-E4B-it}"
ADAPTER="${ADAPTER:-artifacts/adapter/final}"
MERGED="${MERGED:-artifacts/merged}"
OUTDIR="${OUTDIR:-artifacts/gguf}"
NAME="${NAME:-gemma-4-E4B-it-rnmath}"
LLAMA="${LLAMA:-$HOME/src/llama.cpp}"
PY=".venv/bin/python"
QUANT="$LLAMA/build-vulkan/bin/llama-quantize"

for f in "$PY" "$QUANT" "$LLAMA/convert_hf_to_gguf.py"; do
    [[ -e "$f" ]] || { echo "missing $f" >&2; exit 1; }
done
[[ -f "$BASE/config.json" ]] || { echo "no base model at $BASE: run scripts/fetch_base.sh" >&2; exit 1; }
[[ -f "$ADAPTER/adapter_config.json" ]] || { echo "no adapter at $ADAPTER: train first" >&2; exit 1; }

mkdir -p "$OUTDIR"
BF16="$OUTDIR/$NAME-BF16.gguf"
Q8="$OUTDIR/$NAME-Q8_0.gguf"

echo ">> 1/3 merge adapter -> $MERGED"
"$PY" scripts/merge_lora.py --base "$BASE" --adapter "$ADAPTER" --out "$MERGED"

echo ">> 2/3 convert -> $BF16"
"$PY" "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype bf16 --outfile "$BF16"

echo ">> 3/3 quantize -> $Q8"
"$QUANT" "$BF16" "$Q8" Q8_0

ls -la "$BF16" "$Q8"

cat <<NEXT

Verify:
  - $Q8 is roughly the size of ~/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf (~8.0 GB)
  - its embedded chat template equals the stock GGUF's (they were byte-identical for the
    base on 2026-10-11; a difference would confound the A/B):
      PYTHONPATH=$LLAMA/gguf-py $PY -c 'from gguf import GGUFReader as R; t=lambda p: R(p).fields["tokenizer.chat_template"].contents(); print(t("$Q8")==t("$HOME/models/gemma4-e4b/gemma-4-E4B-it-Q8_0.gguf"))'
  - perplexity is sane against the stock file (same text, same binary):
      $LLAMA/build-vulkan/bin/llama-perplexity -m $Q8 -f <wikitext-2 test file> -ngl 99

Nothing here is deployed.
NEXT
