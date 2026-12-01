#!/usr/bin/env bash
# Plan step 1 (docs/plan-after-109.md): re-export all 250 papers (config/corpus.jsonl holds the 150
# original and the 100 extension papers, with their train/eval split) with the pinned app build, so
# train and eval come from one extraction. Then compare against the old exports, per split.
# Stop the resident llama services first (operator: bash ~/Projects/caveowl/takedown_servers.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=data/out/corpus-v7
L=data/out/corpus-v7.log
say() { echo "$(date +%T) $*" | tee -a "$L"; }
TOOL=$(.venv/bin/python -c "import sys; sys.path.insert(0, 'src'); from rnmath.app_check import tool_path; print(tool_path())")
say "app tool: $TOOL ($(cat artifacts/app-tool/SOURCE.txt))"
bash scripts/memlog.sh artifacts/memlog-reexport-v7.txt & MEM=$!
trap 'kill $MEM 2>/dev/null' EXIT

"$TOOL" export --corpus config/corpus.jsonl --pdf-dir data/corpus/pdf --out "$OUT" \
  >> data/out/corpus-v7-export.log 2>&1
say "export exit $?: $(ls -d "$OUT"/*/ | wc -l) documents, $(cat "$OUT"/*/passages.jsonl | wc -l) passages"

# The old exports, side by side in one tree (their document names do not overlap), only documents
# still in the manifest (1411.2907 was replaced out: the tool failed on it).
OLD=data/out/compare/old-all
rm -rf "$OLD" && mkdir -p "$OLD"
IN=$(.venv/bin/python -c "import json; print(' '.join(json.loads(l)['id'].replace('/', '_') for l in open('config/corpus.jsonl')))")
for d in data/out/corpus/*/ data/out/corpus-ext1/*/; do
  n=$(basename "$d"); [[ " $IN " == *" $n "* ]] && ln -s "$(realpath "$d")" "$OLD/$n"
done
for split in eval train; do
  .venv/bin/python scripts/compare_exports.py "$OLD" "$OUT" --split $split > data/out/compare/v7-$split.txt 2>&1
  say "compare $split: $(grep -A7 '^total:' data/out/compare/v7-$split.txt | tr '\n' ' ')"
done
say "done; restore the services (operator: bash ~/Projects/caveowl/restore_servers.sh)"
