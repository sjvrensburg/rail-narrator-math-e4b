#!/usr/bin/env bash
# Download google/gemma-4-E4B-it at the revision cavegemma-e4b pins, into artifacts/base/.
# Run by hand, once: bash scripts/fetch_base.sh            (about 16 GB)
#                    bash scripts/fetch_base.sh --tokenizer-only   (about 32 MB, enough for --prepare-only)
# The repo is not gated, so no token is needed.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="google/gemma-4-E4B-it"
REVISION="${REVISION:-ee0ef6023621cff504d758262d4e04895a5af4a2}"   # same pin as cavegemma-e4b
DEST="artifacts/base/gemma-4-E4B-it"
mkdir -p "$DEST"

if [[ "${1:-}" == "--tokenizer-only" ]]; then
  PATTERNS=(--include "tokenizer*" --include "chat_template.jinja" --include "*.json")
  PATTERNS+=(--exclude "*.safetensors")
else
  PATTERNS=()
fi

hf download "$REPO" --revision "$REVISION" --local-dir "$DEST" "${PATTERNS[@]}"
echo "base at $DEST (revision $REVISION)"
