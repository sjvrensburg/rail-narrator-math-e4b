#!/usr/bin/env bash
# Merge a LoRA adapter into its base and convert to a BF16 GGUF with the resident llama services down
# (a large merge needs most of the unified memory); the services are restored on exit, success or not.
#   bash scripts/merge_test.sh BASE_DIR ADAPTER_DIR MERGED_DIR OUT_BF16.gguf LOG
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=$1; ADAPTER=$2; MERGED=$3; GGUF=$4; L=$5
say() { echo "$(date +%T) $*" | tee -a "$L"; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
trap 'CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored: $(systemctl --user list-units "llama-*" --state=active --no-legend | wc -l) active"' EXIT
say "merge"
.venv/bin/python scripts/merge_lora.py --base "$BASE" --adapter "$ADAPTER" --out "$MERGED" >> "$L" 2>&1
rc=$?; say "merge exit $rc"; [ $rc = 0 ] || exit 1
say "convert"
.venv/bin/python ~/src/llama.cpp/convert_hf_to_gguf.py "$MERGED" --outtype bf16 --outfile "$GGUF" >> "$L" 2>&1
rc=$?; say "convert exit $rc: $(ls -la "$GGUF" 2>/dev/null | awk '{print $5}') bytes"
