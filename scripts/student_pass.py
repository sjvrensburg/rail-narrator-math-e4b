"""The student's own first answers on TRAIN passages, judged by the app: input for on-policy repair data.

Runs a served model (llama-server, OpenAI-compatible) over every train passage of an export, with
the exact app request (teacher._messages, as eval/gate.py), and records each first answer with the
app's verdict. The refused ones become repair exchanges for the teacher (teacher.py repair): the
student's cleaned answer and the app's RepairRequest, as the app would send them. The student's
answers are never training targets; only the teacher's repairs are.

Train split only (eval documents must stay unseen). Resumable: passages already in --out are skipped.

    .venv/bin/python scripts/student_pass.py data/out/corpus --endpoint http://127.0.0.1:8303/v1 \
        --model r2 --out data/out/onpolicy/student-r2.jsonl --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "eval")]

from gate import ask  # noqa: E402
from teacher import _messages  # noqa: E402

from rnmath.app_check import AppChecker, prompt_rule_problems  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="export root (every */passages.jsonl)")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    done = set()
    if args.out.exists():
        done = {json.loads(ln)["id"] for ln in args.out.read_text(encoding="utf-8").splitlines() if ln.strip()}
    jobs = []
    for f in sorted(args.root.glob("*/passages.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r.get("split") == "train" and r.get("images") and r["id"] not in done:
                jobs.append((r, f.parent))
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(done)} already answered, {len(jobs)} to send", flush=True)

    checker = AppChecker()

    def run(job):
        rec, d = job
        try:
            reply, finish = ask(args.endpoint, args.model, _messages(rec, d), args.max_tokens)
        except Exception as e:
            return {"id": rec["id"], "error": str(e)}
        if finish != "stop":
            return {"id": rec["id"], "document": d.name, "reply": reply, "finish": finish,
                    "spoken": reply, "app_problems": [f"cut off ({finish})"], "rule_problems": []}
        v = checker.verdict(reply, rec)
        return {"id": rec["id"], "document": d.name, "reply": reply, "finish": finish,
                "spoken": v["spoken"], "app_problems": v["problems"],
                "rule_problems": prompt_rule_problems(v["spoken"], rec)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    refused = n = 0
    with args.out.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(run, jobs):
            if "error" in r:
                print(f"{r['id']}: {r['error']}", file=sys.stderr)
                continue  # not written: retried on the next run
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            n += 1
            refused += bool(r["app_problems"]) and r["finish"] == "stop"
            if n % 500 == 0:
                print(f"  {n}/{len(jobs)}: app refused {refused} ({refused / n:.1%})", flush=True)
    checker.close()
    print(f"done: {n} answered, app refused {refused} (repairable: finished answers only)")


if __name__ == "__main__":
    main()
