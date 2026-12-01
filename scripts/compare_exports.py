"""Compare two exports of the same documents (e.g. after the app's extraction changed).

Passages are matched per document and page by text similarity, so ids may differ between tool
versions. Reports per document and in total: passages kept / changed / new / gone (new ones are
often sentences now recognised as maths), run-on passages, formula disagreements, warnings, and
leftover odd characters (U+033A, U+FFFD, private-use).

    .venv/bin/python scripts/compare_exports.py data/out/corpus data/out/corpus-eval-v6 [--split eval]
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

ODD = re.compile("[̺�-]")
LONG = 1500  # characters: a passage longer than this is almost always a run-on


def load(root: Path, split: str | None) -> dict[str, list[dict]]:
    out = {}
    for f in sorted(root.glob("*/passages.jsonl")):
        rows = [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [r for r in rows if not split or r.get("split") == split]
        if rows:
            out[f.parent.name] = rows
    return out


def norm(t: str) -> str:
    return " ".join(t.split())


def stats(rows: list[dict]) -> Counter:
    c = Counter()
    for r in rows:
        c["passages"] += 1
        c[r["kind"]] += 1
        c["long"] += len(r["text_layer"]) > LONG
        c["odd chars"] += len(ODD.findall(r["text_layer"]))
        c["formula disagrees"] += bool(r.get("formula_disagrees"))
        c["warnings"] += len(r.get("warnings") or [])
    return c


def match(old: list[dict], new: list[dict]) -> Counter:
    c = Counter()
    by_page: dict[int, list[dict]] = {}
    for r in old:
        by_page.setdefault(r["page"], []).append(r)
    used = set()
    for r in new:
        cands = [o for o in by_page.get(r["page"], []) if id(o) not in used]
        best, score = None, 0.0
        for o in cands:
            s = difflib.SequenceMatcher(None, norm(o["text_layer"]), norm(r["text_layer"])).quick_ratio()
            if s > score:
                best, score = o, s
        if best is not None and score >= 0.6:
            used.add(id(best))
            c["identical" if norm(best["text_layer"]) == norm(r["text_layer"]) else "changed"] += 1
        else:
            c["new"] += 1
    c["gone"] = len(old) - len(used)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--split", default="eval")
    args = ap.parse_args()
    old, new = load(args.old, args.split), load(args.new, args.split)
    docs = sorted(set(old) | set(new))
    tot_o, tot_n, tot_m = Counter(), Counter(), Counter()
    print(f"{'document':14s} {'old':>5s} {'new':>5s} {'same':>5s} {'chg':>5s} {'new+':>5s} {'gone':>5s} {'long o/n':>9s} {'odd o/n':>9s} {'fdis o/n':>9s}")
    for d in docs:
        so, sn = stats(old.get(d, [])), stats(new.get(d, []))
        m = match(old.get(d, []), new.get(d, []))
        tot_o += so
        tot_n += sn
        tot_m += m
        print(f"{d:14s} {so['passages']:5d} {sn['passages']:5d} {m['identical']:5d} {m['changed']:5d} {m['new']:5d} "
              f"{m['gone']:5d} {so['long']:4d}/{sn['long']:<4d} {so['odd chars']:4d}/{sn['odd chars']:<4d} "
              f"{so['formula disagrees']:4d}/{sn['formula disagrees']:<4d}")
    print("\ntotal:", f"{tot_o['passages']} -> {tot_n['passages']} passages;",
          f"identical {tot_m['identical']}, changed {tot_m['changed']}, new {tot_m['new']}, gone {tot_m['gone']}")
    for k in ("SentenceWithMaths", "DisplayEquation", "long", "odd chars", "formula disagrees", "warnings"):
        print(f"  {k:18s} {tot_o[k]:6d} -> {tot_n[k]:6d}")


if __name__ == "__main__":
    main()
