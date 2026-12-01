"""Re-judge stored answers with the current app validator (after the app's validator changes).

Reads a student_pass.py file, asks the current check (rnmath.app_check, artifacts/app-tool) again
for every finished answer, and writes the file with fresh verdicts and the tool it used. Answers
are not regenerated; only the verdicts change.

    .venv/bin/python scripts/rejudge.py data/out/onpolicy/student-r2.jsonl data/out/onpolicy/student-r2-v6.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath.app_check import AppChecker, prompt_rule_problems, tool_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT / "data/out/corpus")
    args = ap.parse_args()
    rows = [json.loads(ln) for ln in args.src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    want = {r["id"] for r in rows}
    recs = {}
    for f in args.root.glob("*/passages.jsonl"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r["id"] in want:
                recs[r["id"]] = r
    before = after = 0
    with AppChecker() as chk, args.out.open("w", encoding="utf-8") as out:
        for r in rows:
            if r.get("finish") == "stop":
                before += bool(r["app_problems"])
                v = chk.verdict(r["reply"], recs[r["id"]])
                r = {**r, "spoken": v["spoken"], "app_problems": v["problems"], "speakable": v["speakable"],
                     "rule_problems": prompt_rule_problems(v["spoken"], recs[r["id"]]), "judged_by": tool_path()}
                after += bool(r["app_problems"])
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} answers; app refused {before} before, {after} now ({tool_path()})")


if __name__ == "__main__":
    main()
