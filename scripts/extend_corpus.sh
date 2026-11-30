#!/usr/bin/env bash
# Extension 1, unattended: download the new PDFs, export them with the app's tool, teach them
# (thinking high, guidance C, app repair turn, symbol filter), merge, and add caveman thinking notes.
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/out/extend1.log; say() { echo "$(date +%T) $*" | tee -a "$L"; }
# The export uses the pinned app build (rnmath.app_check.tool_path), not the copy on PATH.
TOOL=$(.venv/bin/python -c "import sys; sys.path.insert(0, 'src'); from rnmath.app_check import tool_path; print(tool_path())")
say "app tool: $TOOL"
.venv/bin/python scripts/curate_arxiv.py download >> "$L" 2>&1; say "download: $(tail -1 "$L")"
"$TOOL" export --corpus config/corpus-ext1.jsonl --pdf-dir data/corpus/pdf \
  --out data/out/corpus-ext1 >> data/out/extend1-export.log 2>&1; say "export exit $?: $(ls data/out/corpus-ext1 | wc -l) documents"
K=(~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY --)
"${K[@]}" .venv/bin/python scripts/teacher.py generate-corpus data/out/corpus-ext1 --out-dir data/out/teacher-ext1 \
  --split train --thinking high --guidance config/teacher-guidance/c-scoped.md --dry-run >> "$L" 2>&1
"${K[@]}" .venv/bin/python scripts/teacher.py generate-corpus data/out/corpus-ext1 --out-dir data/out/teacher-ext1 \
  --split train --thinking high --guidance config/teacher-guidance/c-scoped.md --workers 8 >> "$L" 2>&1
rc=$?; say "teacher exit $rc"; [ $rc = 0 ] || exit 1
.venv/bin/python scripts/teacher.py merge data/out/targets-train-ext1.jsonl --out-dir data/out/teacher-ext1 >> "$L" 2>&1
say "merged: $(wc -l < data/out/targets-train-ext1.jsonl) rows"
"${K[@]}" .venv/bin/python scripts/summarise_traces.py data/out/targets-train-ext1.jsonl \
  data/out/targets-train-ext1-thinking.jsonl --workers 8 >> "$L" 2>&1
say "thinking notes exit $?: $(wc -l < data/out/targets-train-ext1-thinking.jsonl) rows"
