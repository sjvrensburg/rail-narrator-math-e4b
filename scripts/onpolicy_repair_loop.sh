#!/usr/bin/env bash
# Teacher repairs of the student's refused answers while the student pass runs: every 30 min on a
# snapshot of its output, then once more when it finishes. Resumable: each run skips repaired ids.
cd "$(dirname "$0")/.."
S=data/out/onpolicy/student-r2.jsonl; LOG=data/out/onpolicy/student-r2.log
run() {
  cp "$S" data/out/onpolicy/student-r2.snapshot.jsonl
  echo "$(date +%T) repair pass on $(wc -l < data/out/onpolicy/student-r2.snapshot.jsonl) student answers"
  ~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py repair \
    data/out/onpolicy/student-r2.snapshot.jsonl data/out/onpolicy-repairs-r2.jsonl --root data/out/corpus \
    --student-model r2 --thinking high --guidance config/teacher-guidance/c-scoped.md --workers 8 2>&1 | tail -3
  code=${PIPESTATUS[0]}; echo "$(date +%T) repair exit $code"
  [ "$code" = 3 ] && { echo "balance exhausted or key refused: stopping"; exit 3; }
}
until grep -q "^exit" "$LOG"; do run; sleep 1800; done
run; echo "$(date +%T) done"
