"""Blind meaning check: accuracy, naturalness and verbosity of 2-4 systems on a fixed passage set.

The gate (eval/gate.py) checks form only. This is the measure of the goal: answers a listener can
trust (accuracy), that sound natural, without excess words. Judges are reviewer agents given
eval/meaning_judge.md; this script prepares their blinded batches and aggregates their verdicts.

    # answers: a gate report (final attempt), a teacher log (final spoken), or a student pass file;
    # FILE@first takes a gate report's first answer instead
    .venv/bin/python eval/meaning_check.py prepare RUN_DIR \
        stock=data/out/gate/stock.jsonl r2=data/out/gate/tuned-r2.jsonl \
        deepseek=data/out/reference/deepseek-meaning300.log.jsonl
    # ... one judge agent per RUN_DIR/batch*.jsonl, prompt from RUN_DIR/judge-prompt-*.md ...
    .venv/bin/python eval/meaning_check.py aggregate RUN_DIR [--reference deepseek]

The passage set is eval/meaning300-ids.txt (300 eval passages, seed 42), fixed so runs compare. From
the math-interpret/7 re-export (data/out/corpus-v7) it is a new series, drawn by
`meaning_check.py ids --root data/out/corpus-v7`; the old set is eval/meaning300-ids-v6.txt and
belongs to data/out/corpus (pass --root to prepare).
Verbosity is also measured mechanically: spoken words per passage relative to --reference.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IDS = ROOT / "eval/meaning300-ids.txt"
JUDGE = ROOT / "eval/meaning_judge.md"
KEYS = "ABCD"


def final_answers(path: Path, attempt: int = -1) -> dict[str, str]:
    """id -> the answer the app would speak: a gate report's "spoken_attempt" (math-interpret/7: a
    first answer kept for style alone when the repair is not accepted), else the last attempt of a
    gate report or teacher log. attempt=0 takes the first answer instead (before the repair turn)."""
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "attempts" in r:
            k = r.get("spoken_attempt") if attempt == -1 else None
            a = r["attempts"][attempt if k is None else k]
            out[r["id"]] = a.get("spoken") or a.get("reply") or ""
        elif "reply" in r:
            out[r["id"]] = r.get("spoken") or r["reply"]
    return out


def passages(ids: set[str], root: Path) -> dict[str, dict]:
    out = {}
    for f in glob.glob(str(root / "*/passages.jsonl")):
        for ln in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r["id"] in ids:
                if r["split"] != "eval":
                    sys.exit(f"{r['id']} is not an eval passage")
                out[r["id"]] = r
    return out


def cmd_prepare(args) -> None:
    systems = dict(s.split("=", 1) for s in args.systems)
    if not 2 <= len(systems) <= 4:
        sys.exit("give 2 to 4 systems as name=file")
    ids = (args.ids or IDS).read_text().split()
    ans = {}
    for name, f in systems.items():
        # name=file@first: the first answer, before the repair turn
        first = f.endswith("@first")
        ans[name] = final_answers(Path(f.removesuffix("@first")), 0 if first else -1)
    missing = {n: sum(i not in a for i in ids) for n, a in ans.items()}
    if any(missing.values()):
        sys.exit(f"answers missing for some passages: {missing}")
    P = passages(set(ids), args.root)
    if len(P) != len(set(ids)):
        sys.exit(f"{len(set(ids)) - len(P)} ids are not in {args.root}: wrong --root for this id set?")
    rng = random.Random(args.seed)
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    key = {}
    per = math.ceil(len(ids) / args.batches)
    template = args.judge.read_text(encoding="utf-8")
    if args.extra:
        # extra instructions (e.g. a per-passage question) go before the output format
        template = template.replace("\nWrite results to", "\n" + args.extra.read_text(encoding="utf-8")
                                    .replace("{", "{{").replace("}", "}}") + "\nWrite results to", 1)
    for b in range(args.batches):
        batch = run / f"batch{b}.jsonl"
        with batch.open("w", encoding="utf-8") as o:
            for i in ids[b * per:(b + 1) * per]:
                p = P[i]
                names = list(systems)
                rng.shuffle(names)
                key[i] = dict(zip(KEYS, names, strict=False))
                formulas = [f.get("latex", "") if isinstance(f, dict) else (f or "") for f in p.get("formulas") or []]
                o.write(json.dumps({
                    "id": i, "kind": p["kind"], "text_layer": p["text_layer"][:1500],
                    "formula_latex": [x[:800] for x in formulas if x][:4],
                    "context_before": p.get("context_before", "")[-300:],
                    "context_after": p.get("context_after", "")[:200],
                    "answers": {k: ans[n][i] for k, n in key[i].items()}}, ensure_ascii=False) + "\n")
        (run / f"judge-prompt-{b}.md").write_text(
            template.format(batch=batch, verdict=run / f"verdict{b}.jsonl"), encoding="utf-8")
    (run / "key.json").write_text(json.dumps({"systems": systems, "key": key}, indent=1), encoding="utf-8")
    print(f"{len(ids)} passages, {len(systems)} systems -> {args.batches} batches in {run}")


def _sign_test(a: int, b: int) -> float:
    """Two-sided exact sign test p-value for a vs b discordant pairs."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_aggregate(args) -> None:
    run = args.run_dir
    K = json.loads((run / "key.json").read_text(encoding="utf-8"))
    systems, key = list(K["systems"]), K["key"]
    V = [json.loads(ln) for f in sorted(run.glob("verdict*.jsonl"))
         for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen = {v["id"] for v in V}
    if seen != set(key) or len(V) != len(key):
        sys.exit(f"verdicts cover {len(seen)} of {len(key)} passages ({len(V)} lines)")
    by = {s: [] for s in systems}
    best = Counter()
    for v in V:
        k = key[v["id"]]
        for letter, name in k.items():
            by[name].append((v["id"], v["answers"][letter]))
        best["tie" if v["best"] == "tie" else k[v["best"]]] += 1
    words = {s: final_answers(Path(f.removesuffix("@first")), 0 if f.endswith("@first") else -1)
             for s, f in K["systems"].items()}
    ref = args.reference if args.reference in systems else None
    n = len(key)
    print(f"{n} passages; judges' best on meaning: {dict(best)}")
    head = f"{'system':10s} {'correct':>8s} {'minor':>6s} {'wrong':>6s} {'omit':>5s} {'pad':>4s} {'natural':>8s} {'long':>5s} {'terse':>6s} {'words':>6s}"
    print(head + (f" {'vs ' + ref:>9s}" if ref else ""))
    wrong = {}
    for s in systems:
        rows = [a for _, a in by[s]]
        f = Counter(a["fidelity"] for a in rows)
        wrong[s] = {i for i, a in by[s] if a["fidelity"] == "wrong"}
        nat = statistics.mean(a.get("natural", 2) for a in rows)
        L = Counter(a.get("length", "ok") for a in rows)
        w = [len(words[s][i].split()) for i in key]
        line = (f"{s:10s} {f['correct'] / n:8.0%} {f['minor'] / n:6.0%} {f['wrong'] / n:6.0%} "
                f"{sum(a['omission'] for a in rows) / n:5.0%} {sum(a['padding'] for a in rows) / n:4.0%} "
                f"{nat:8.2f} {L['long'] / n:5.0%} {L['terse'] / n:6.0%} {statistics.median(w):6.0f}")
        if ref:
            ratio = statistics.median(len(words[s][i].split()) / max(1, len(words[ref][i].split())) for i in key)
            line += f" {ratio:9.2f}"
        print(line)
    print("paired 'wrong' (only one of the two wrong), exact sign test:")
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            x, y = len(wrong[a] - wrong[b]), len(wrong[b] - wrong[a])
            print(f"  {a} vs {b}: {x} vs {y}, p = {_sign_test(x, y):.3f}")
    print("per batch (judge consistency), wrong counts:")
    for f in sorted(run.glob("verdict*.jsonl")):
        c = Counter()
        for ln in f.read_text(encoding="utf-8").splitlines():
            v = json.loads(ln)
            for letter, name in key[v["id"]].items():
                c[name] += v["answers"][letter]["fidelity"] == "wrong"
        print(f"  {f.name}: " + ", ".join(f"{s} {c[s]}" for s in systems))


def cmd_ids(args) -> None:
    """Draw the fixed passage set: args.n eval passages of an export, seeded, in draw order."""
    ids = sorted(r["id"] for f in args.root.glob("*/passages.jsonl")
                 for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["split"] == "eval")
    pick = random.Random(args.seed).sample(ids, args.n)
    args.out.write_text("\n".join(pick) + "\n", encoding="utf-8")
    print(f"{args.n} of {len(ids)} eval passages in {args.root} -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("run_dir", type=Path)
    p.add_argument("systems", nargs="+", help="name=answers-file, 2 to 4")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ids", type=Path, default=None, help="passage ids (default: eval/meaning300-ids.txt)")
    p.add_argument("--extra", type=Path, default=None, help="extra judge instructions to insert")
    p.add_argument("--judge", type=Path, default=JUDGE, help="judge instructions (eval/meaning_judge_v8.md for math-interpret/8)")
    p.add_argument("--root", type=Path, default=ROOT / "data/out/corpus-v7",
                   help="the export the ids come from (data/out/corpus for meaning300-ids-v6.txt)")
    d = sub.add_parser("ids", help="draw the fixed passage set from an export")
    d.add_argument("--root", type=Path, default=ROOT / "data/out/corpus-v7")
    d.add_argument("--out", type=Path, default=IDS)
    d.add_argument("--n", type=int, default=300)
    d.add_argument("--seed", type=int, default=42)
    a = sub.add_parser("aggregate")
    a.add_argument("run_dir", type=Path)
    a.add_argument("--reference", default="deepseek", help="system the word-count ratio is against")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "aggregate": cmd_aggregate, "ids": cmd_ids}[args.cmd](args)


if __name__ == "__main__":
    main()
