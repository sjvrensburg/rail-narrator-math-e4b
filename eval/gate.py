"""Gate: does a served model narrate held-out passages within the rules the app's prompt states?

Run it for the stock model and for the fine-tune, on the same held-out PASSAGES (not targets), on
the same night, through an OpenAI-compatible endpoint that accepts images (llama-server with the
mmproj, or any compatible server). Requests are the same ones the teacher receives (scripts/teacher.py).

    python eval/gate.py data/out/eval/passages.jsonl --endpoint http://<host>:<port>/v1 --model base
    python eval/gate.py data/out/eval/passages.jsonl --endpoint http://<host>:<port>/v1 --model tuned

The checks are the application's own validator (rail-narrator-interpret-export check) on the FIRST
answer, plus the prompt rules it does not test (rnmath.app_check); the app's repair turn is not
used. They do not judge meaning. Read a sample by hand
(--report writes every reply) before trusting a pass. Thresholds are PROVISIONAL (config/train.toml).
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rnmath.app_check import AppChecker, prompt_rule_problems  # noqa: E402
from teacher import _messages  # noqa: E402  (the same request builder as the teacher)


def ask(endpoint: str, model: str, messages: list[dict], max_tokens: int) -> str:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("passages", type=Path, help="passages.jsonl of the HELD-OUT documents")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    gate = tomllib.loads((ROOT / "config/train.toml").read_text(encoding="utf-8"))["gate"]
    records = [json.loads(ln) for ln in args.passages.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [r for r in records if r.get("images")]
    data_dir = args.passages.parent
    stats, reasons, rows = Counter(), Counter(), []
    checker = AppChecker()
    for rec in records:
        stats["n"] += 1
        try:
            reply = ask(args.endpoint, args.model, _messages(rec, data_dir), args.max_tokens).strip()
        except Exception as e:
            stats["request_failed"] += 1
            rows.append({"id": rec["id"], "error": str(e)})
            continue
        # The first answer, judged as the app judges it, plus the prompt rules the app does not test.
        v = checker.verdict(reply, rec)
        problems = v["problems"] + prompt_rule_problems(v["spoken"], rec)
        if problems:
            for p in problems:
                reasons[p.split(":")[0].split(" (")[0].strip().rstrip(".")] += 1
        else:
            stats["passed"] += 1
        rows.append({"id": rec["id"], "reply": reply, "problems": problems})

    checker.close()
    n = stats["n"] or 1
    rate = stats["passed"] / n
    print(f"model {args.model}: n={stats['n']}  request failures={stats['request_failed']}")
    print(f"  first answer the app would speak  {rate:6.1%}  (gate >= {gate['min_pass_rate']:.0%})")
    for reason, count in reasons.most_common():
        print(f"    broke '{reason}': {count}")
    print("PASS" if rate >= gate["min_pass_rate"] else "FAIL")
    if args.report:
        args.report.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
