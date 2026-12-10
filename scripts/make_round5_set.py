"""Round 5 training rows (math-interpret/7, plan step 4): one model, thinking on and off, from the base.

Every kept target of the rebuilt teacher set (teacher.py merge of data/out/teacher-v7) is used once:
- a target that is a repair becomes a repair-exchange row (`repair_turn`: the refused first answer
  and the app's repair request are the prompt). It is never replayed as a first answer, since a
  repair is not what the app wants first time (rail-narrator#109);
- a first-answer target (including one kept for style alone) carries its thinking note when a
  note was made for exactly this answer (same id and the same target text), so it trains thinking
  on; otherwise it is a plain row, thinking off.
Notes come from scripts/summarise_traces.py output (data/out/targets-train*-thinking.jsonl). No
note is made here, and nothing is hand-written.

    .venv/bin/python scripts/make_round5_set.py data/out/targets-train-v7.jsonl --out data/out/targets-round5.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/out"
NOTES = [OUT / "targets-train-thinking.jsonl", OUT / "targets-train-ext1-thinking.jsonl"]


def _read(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", type=Path)
    ap.add_argument("--out", type=Path, default=OUT / "targets-round5.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-notes", action="store_true",
                    help="plain rows only (math-interpret/8: the /7 thinking notes are not for these answers)")
    args = ap.parse_args()
    notes = {}
    for p in [] if args.no_notes else NOTES:
        for r in _read(p):
            if r.get("thinking_note"):
                notes[r["id"]] = r
    rows, kind = [], Counter()
    for r in _read(args.targets):
        if r.get("split") != "train":
            raise SystemExit(f"{r['id']} is not a train row: refusing")
        r = {k: v for k, v in r.items() if not k.startswith("thinking_note")}
        if r.get("repaired"):
            if not r.get("first_problems"):
                raise SystemExit(f"{r['id']}: repaired without the app's problems")
            if not r.get("first_reply"):
                kind["left out: repair of an empty first answer"] += 1  # teaches nothing
                continue
            rows.append({**r, "repair_turn": True})
            kind["repair"] += 1
            continue
        n = notes.get(r["id"])
        if n and n["target"] == r["target"]:
            rows.append({**r, "thinking_note": n["thinking_note"],
                         "thinking_note_source": n.get("thinking_note_source")})
            kind["think"] += 1
        else:
            rows.append(r)
            kind["plain"] += 1
        kind["kept for style"] += bool(r.get("kept_for_style"))
    random.Random(args.seed).shuffle(rows)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {args.out}: {dict(kind)}; from {len({r['document'] for r in rows})} train documents")


if __name__ == "__main__":
    main()
