#!/usr/bin/env bash
# Upload artifacts/release/* to Hugging Face as PUBLIC repos under stefanj0. Needs the operator's go-ahead (publishing is outward-facing).
#   scripts/make_model_cards.py first, review the cards, then:  bash scripts/upload_release.sh [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
for d in artifacts/release/*/; do
  n=$(basename "$d")
  echo ">> stefanj0/$n"
  [ "${1:-}" = "--dry-run" ] && { ls -L "$d"; continue; }
  ~/.local/bin/obsidian-keys run HF_TOKEN -- hf repos create "stefanj0/$n" --repo-type model --exist-ok
  ~/.local/bin/obsidian-keys run HF_TOKEN -- hf upload "stefanj0/$n" "$d" . --repo-type model
done
