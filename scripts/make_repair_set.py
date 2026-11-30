"""Round-2 training rows: the app's repair exchange, plus replay of ordinary rows.

Every row comes from targets-train.jsonl (teacher output, train split, kept by the app's validator),
so nothing is hand-written and no eval document enters. A repaired row becomes a repair-exchange row
(`repair_turn`: the teacher's refused first answer and the app's RepairRequest are the prompt, the
repaired answer is the target; see train_vlm.conversation). The same number of rows, drawn at random
from all train rows, are replayed as ordinary first-answer rows so the first answer does not drift.

    .venv/bin/python scripts/make_repair_set.py [--replay 1.0] [--seed 2026]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/out/targets-train.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/out/targets-round2.jsonl")
    ap.add_argument("--replay", type=float, default=1.0, help="replay rows per repair row")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in args.src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if any(r.get("split") != "train" for r in rows):
        raise SystemExit("source has non-train rows: refusing")
    repair = [{**r, "repair_turn": True} for r in rows
              if r.get("repaired") and r.get("first_reply") and r.get("first_problems")]
    rng = random.Random(args.seed)
    replay = rng.sample(rows, min(len(rows), round(len(repair) * args.replay)))
    out = repair + replay
    rng.shuffle(out)
    # Same directory as the source, so the relative image paths still resolve.
    if args.out.parent.resolve() != args.src.parent.resolve():
        raise SystemExit("write next to the source file: image paths are relative to it")
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    problems = Counter(p.split(":")[0].split(" (")[0] for r in repair for p in r["first_problems"])
    print(f"{len(repair)} repair-exchange rows + {len(replay)} replay rows -> {args.out}")
    print(f"  from {len({r['document'] for r in out})} train documents; first-answer problems repaired:")
    for p, n in problems.most_common():
        print(f"    {n:5d}  {p}")


if __name__ == "__main__":
    main()
