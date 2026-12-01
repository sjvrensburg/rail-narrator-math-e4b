"""Re-judge stored answers with the current app validator (after the app's validator changes).

Reads a student_pass.py file, asks the current check (rnmath.app_check, artifacts/app-tool) again
for every finished answer, and writes the file with fresh verdicts and the tool it used. Answers
are not regenerated; only the verdicts change.

    .venv/bin/python scripts/rejudge.py data/out/onpolicy/student-r2.jsonl data/out/onpolicy/student-r2-v6.jsonl

With --teacher-logs, SRC and OUT are directories of teacher.py logs (<doc>.log.jsonl): every finished
attempt is judged again against the passage it was made for (--root, the export the teacher saw),
`kept` and the target choice (teacher._target) are redone, and the counts of what changed are
printed. Where the first answer now passes, the app would never have asked for the repair: the
stored repair is dropped from the attempts (kept under "dropped_repair"). A repair that remains was
asked with the old validator's complaint, which may differ from the new one. Rebuild rows from OUT
with `teacher.py refilter ROOT --out-dir OUT`.

    .venv/bin/python scripts/rejudge.py --teacher-logs data/out/teacher data/out/teacher-v7judge
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath.app_check import AppChecker, prompt_rule_problems, tool_path  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from teacher import _target  # noqa: E402


def _records(root: Path, want: set[str] | None = None) -> dict[str, dict]:
    recs = {}
    for f in root.glob("*/passages.jsonl"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if want is None or r["id"] in want:
                recs[r["id"]] = r
    return recs


def teacher_logs(src: Path, out_dir: Path, root: Path) -> None:
    from collections import Counter
    recs = _records(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = Counter()
    with AppChecker() as chk:
        for log in sorted(src.glob("*.log.jsonl")):
            lines = []
            for ln in log.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                e = json.loads(ln)
                if "error" in e:
                    lines.append(e)
                    continue
                rec = recs[e["id"]]
                attempts = e["attempts"]
                was_kept, was_repaired = e["kept"], len(attempts) > 1 and e.get("repaired", False)
                first_was_refused = bool(attempts[0]["app_problems"])
                for a in attempts:
                    if a.get("finish_reason", "stop") != "stop" or a.get("source"):
                        continue  # a cut-off answer stays a failure; a student's answer is not re-judged
                    v = chk.verdict(a["reply"], rec)
                    a.update(spoken=v["spoken"], app_problems=v["problems"], speakable=v["speakable"],
                             rule_problems=prompt_rule_problems(v["spoken"], rec))
                if len(attempts) > 1 and not attempts[0]["app_problems"] and not attempts[0].get("source"):
                    e["dropped_repair"] = attempts[1:]
                    attempts = e["attempts"] = attempts[:1]
                k, problems = _target(attempts, rec)
                kept = k is not None and not problems
                e.update(kept=kept, repaired=kept and k > 0, spoken_attempt=k,
                         kept_for_style=kept and bool(attempts[k]["app_problems"]), judged_by=tool_path())
                c["entries"] += 1
                c["first refused: before"] += first_was_refused
                c["first refused: now"] += bool(attempts[0]["app_problems"])
                c["kept: before"] += was_kept
                c["kept: now"] += kept
                c["refused -> kept"] += kept and not was_kept
                c["kept -> refused"] += was_kept and not kept
                c["repaired target -> first answer"] += was_kept and was_repaired and kept and k == 0
                c["kept for style alone"] += e["kept_for_style"]
                c["target is a repair: now"] += e["repaired"]
                c["target is a repair: before"] += was_kept and was_repaired
                lines.append(e)
            (out_dir / log.name).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in lines),
                                            encoding="utf-8")
    for k, v in c.items():
        print(f"  {k:34s} {v}")
    print(f"judged by {tool_path()}; logs -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT / "data/out/corpus")
    ap.add_argument("--teacher-logs", action="store_true", help="SRC and OUT are teacher log directories")
    args = ap.parse_args()
    if args.teacher_logs:
        teacher_logs(args.src, args.out, args.root)
        return
    rows = [json.loads(ln) for ln in args.src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs = _records(args.root, {r["id"] for r in rows})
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
