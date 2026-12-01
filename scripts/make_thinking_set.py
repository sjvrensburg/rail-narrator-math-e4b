"""Training rows for the thinking model: rows with caveman thinking notes, plus thinking-off rows.

One model, two modes. Rows that carry `thinking_note` are rendered with thinking enabled and the
note in the thinking channel (train_vlm.conversation/encode); all other rows are rendered with
thinking off, as rounds 1-3 were. The mix keeps both modes trained, so the same weights can be
evaluated with thinking on and off. All rows are teacher output from train documents.

    .venv/bin/python scripts/make_thinking_set.py --out data/out/targets-think1.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/out"


def _read(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "targets-think1.jsonl")
    ap.add_argument("--ext-think", type=int, default=6000)
    ap.add_argument("--base-think", type=int, default=1500)
    ap.add_argument("--ext-plain", type=int, default=2000)
    ap.add_argument("--repair", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    ext_notes = _read(OUT / "targets-train-ext1-thinking.jsonl")
    base_notes = _read(OUT / "targets-train-thinking.jsonl")
    ext_all = _read(OUT / "targets-train-ext1.jsonl")
    repairs = [r for r in _read(OUT / "targets-round3.jsonl") if r.get("repair_turn")]

    pick = lambda rows, n: rng.sample(rows, min(n, len(rows)))  # noqa: E731
    think = pick(ext_notes, args.ext_think) + pick(base_notes, args.base_think)
    used = {r["id"] for r in think}
    # Thinking-off rows from the extension: different passages, single-turn, no note.
    plain_pool = [{k: v for k, v in r.items() if not k.startswith("thinking_note")}
                  for r in ext_all if r["id"] not in used and not r.get("repaired")]
    plain = pick(plain_pool, args.ext_plain)
    rep = [{k: v for k, v in r.items() if not k.startswith("thinking_note")} for r in pick(repairs, args.repair)]
    rows = think + plain + rep
    if any(r.get("split") != "train" for r in rows):
        raise SystemExit("non-train rows: refusing")
    rng.shuffle(rows)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    kind = Counter("think" if r.get("thinking_note") else ("repair" if r.get("repair_turn") else "plain")
                   for r in rows)
    print(f"{len(rows)} rows -> {args.out}: {dict(kind)}; from {len({r['document'] for r in rows})} train documents")


if __name__ == "__main__":
    main()
