"""Repair-round training rows: the app's repair exchange, plus replay of ordinary rows.

Every row is teacher output kept by the app's validator, from train documents only, so nothing is
hand-written and no eval document enters. A repaired row becomes a repair-exchange row
(`repair_turn`: the refused first answer and the app's RepairRequest are the prompt, the repaired
answer is the target; see train_vlm.conversation). Rows drawn at random from the source are
replayed as ordinary first-answer rows so the first answer does not drift.

--extra adds repair rows made for a student's own refused answers (teacher.py repair; on-policy).
Any repaired answer that drops the passage's symbols (rnmath.symbols) is left out, whether it is
used as a repair target or replayed as a first answer (operator's decision, 2026-11-30).

    .venv/bin/python scripts/make_repair_set.py                                   # round 2
    .venv/bin/python scripts/make_repair_set.py --extra data/out/onpolicy-repairs-r2.jsonl \
        --out data/out/targets-round3.jsonl                                       # round 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath.symbols import passage_text, symbol_loss_problem  # noqa: E402


def _read(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _drops_symbols(r: dict) -> bool:
    return bool(r.get("repaired") and r.get("first_reply")
                and symbol_loss_problem(r["first_reply"], r["target"], passage_text(r)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/out/targets-train.jsonl")
    ap.add_argument("--extra", type=Path, action="append", default=[],
                    help="more repair rows (teacher.py repair output), beside --src")
    ap.add_argument("--out", type=Path, default=ROOT / "data/out/targets-round2.jsonl")
    ap.add_argument("--replay", type=float, default=1.0, help="replay rows per repair row")
    ap.add_argument("--no-symbol-filter", action="store_true", help="round 2 as it was built")
    ap.add_argument("--no-src-repairs", action="store_true",
                    help="repair rows only from --extra (on-policy); --src still supplies the replay")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    for p in [args.out, *args.extra]:
        # Image paths are relative to the file they sit in, so every file shares one directory.
        if p.parent.resolve() != args.src.parent.resolve():
            raise SystemExit(f"{p} must sit beside {args.src}: image paths are relative to it")
    rows = _read(args.src)
    extra = [r for p in args.extra for r in _read(p)]
    if any(r.get("split") != "train" for r in rows + extra):
        raise SystemExit("non-train rows: refusing")

    filt = not args.no_symbol_filter
    dropped = Counter()
    repair = []
    for r in (extra if args.no_src_repairs else rows + extra):
        if not (r.get("repaired") and r.get("first_reply") and r.get("first_problems")):
            continue
        if filt and _drops_symbols(r):
            dropped["repair target drops symbols"] += 1
            continue
        repair.append({**r, "repair_turn": True})
    pool = rows
    if filt:
        pool = [r for r in rows if not _drops_symbols(r)]
        dropped["replay candidate drops symbols"] = len(rows) - len(pool)
    rng = random.Random(args.seed)
    replay = rng.sample(pool, min(len(pool), round(len(repair) * args.replay)))
    out = repair + replay
    rng.shuffle(out)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")

    src = Counter("student" if r.get("first_source", "").startswith("student") else "teacher" for r in repair)
    problems = Counter(p.split(":")[0].split(" (")[0] for r in repair for p in r["first_problems"])
    print(f"{len(repair)} repair-exchange rows ({dict(src)} first answers) + {len(replay)} replay rows -> {args.out}")
    print(f"  from {len({r['document'] for r in out})} train documents; left out: {dict(dropped)}")
    for p, n in problems.most_common():
        print(f"    {n:5d}  {p}")


if __name__ == "__main__":
    main()
