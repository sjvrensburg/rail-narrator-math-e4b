#!/usr/bin/env bash
# Upload the 26B round 6 release (artifacts/release-r6-26b) to the public repos; the /7 files stay at tag v7-round5.
set -euo pipefail
cd "$(dirname "$0")/.."
H="$HOME/.local/bin/obsidian-keys run HF_TOKEN -- hf"
d=artifacts/release-r6-26b
$H upload stefanj0/rail-narrator-math-26b-a4b $d/rail-narrator-math-26b-a4b . --repo-type model --commit-message "Round 6 (math-interpret/8)"
$H upload stefanj0/rail-narrator-math-26b-a4b-GGUF $d/rail-narrator-math-26b-a4b-GGUF . --repo-type model --delete "gemma-4-26B-A4B-rnmath-Q*.gguf" --commit-message "Round 6 (math-interpret/8)"
echo UPLOAD_DONE
