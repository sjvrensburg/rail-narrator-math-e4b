"""Speed of a served model on real requests: the app's request for N meaning passages, temperature 0.

    .venv/bin/python scripts/spec_bench.py --endpoint http://127.0.0.1:8301/v1 --workers 4 --n 100 --tag base-w4 \
        [--compare data/out/spec/<baseline>.jsonl]

Reports wall time, generated tokens per second overall and per request (median), and, with --compare, how many
answers are identical to the baseline's (speculative decoding must not change a temperature-0 answer).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

from gate import ask_full  # noqa: E402
from teacher import _messages  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--compare", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=600)
    args = ap.parse_args()
    ids = (ROOT / "eval/meaning300-ids.txt").read_text().split()[: args.n]
    want = set(ids)
    recs = {}
    for f in (ROOT / "data/out/corpus-v7").glob("*/passages.jsonl"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r["id"] in want:
                recs[r["id"]] = (r, f.parent)

    def one(i: str) -> dict:
        rec, d = recs[i]
        t0 = time.monotonic()
        res = ask_full(args.endpoint, "bench", _messages(rec, d), args.max_tokens, False)
        dt = time.monotonic() - t0
        return {"id": i, "content": res["content"], "tokens": res["usage"].get("completion_tokens", 0), "seconds": dt}

    one(ids[0])  # warm-up (model, caches), not counted
    t0 = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, ids))
    wall = time.monotonic() - t0
    toks = sum(r["tokens"] for r in rows)
    out = ROOT / "data/out/spec" / f"{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    per = [r["tokens"] / r["seconds"] for r in rows if r["seconds"] > 0 and r["tokens"] > 5]
    line = (f"{args.tag}: n={len(rows)} workers={args.workers} wall {wall:.1f}s, {toks} tokens, "
            f"{toks / wall:.1f} tok/s overall, per request median {statistics.median(per):.1f} tok/s")
    if args.compare and args.compare.exists():
        base = {json.loads(ln)["id"]: json.loads(ln)["content"] for ln in args.compare.read_text().splitlines()}
        same = sum(base.get(r["id"]) == r["content"] for r in rows)
        line += f"; identical to baseline {same}/{len(rows)}"
    print(line)


if __name__ == "__main__":
    main()
