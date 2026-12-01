"""Seed a teacher output folder for a new export with the answers that still apply (no API call).

A stored log entry is reused when the new export has a passage with the same id (the id carries a
hash of the request, so the request is identical) and the entry is kept under the current validator
(re-judge first: scripts/rejudge.py --teacher-logs). Everything else is left for
`teacher.py generate-corpus ROOT --out-dir OUT`, which skips the seeded passages and asks the rest.
Then `teacher.py refilter ROOT --out-dir OUT` writes the rows for the seeded entries.

    .venv/bin/python scripts/seed_teacher_logs.py data/out/corpus-v7 data/out/teacher-v7 \
        data/out/teacher-v7judge data/out/teacher-ext1-v7judge
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="the new export")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("logs", type=Path, nargs="+", help="folders of re-judged teacher logs")
    args = ap.parse_args()
    stored = {}
    for d in args.logs:
        for f in d.glob("*.log.jsonl"):
            for ln in f.read_text(encoding="utf-8").splitlines():
                e = json.loads(ln)
                if "error" not in e:
                    stored[e["id"]] = e
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reused = refused = 0
    for f in sorted(args.root.glob("*/passages.jsonl")):
        log = args.out_dir / f"{f.parent.name}.log.jsonl"
        if log.exists():
            raise SystemExit(f"{log} exists: seed an empty folder")
        lines = []
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            e = stored.get(r["id"])
            if r.get("split") != "train" or e is None:
                continue
            if e["kept"]:
                lines.append(json.dumps({**e, "seeded_from": "re-judged log"}, ensure_ascii=False))
                reused += 1
            else:
                refused += 1
        if lines:
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"seeded {reused} kept answers into {args.out_dir}; {refused} identical passages left to ask "
          f"again (refused under the current validator)")


if __name__ == "__main__":
    main()
