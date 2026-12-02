"""Gate: does a served model narrate held-out passages within the rules the app's prompt states?

Run it for the stock model and for the fine-tune, on the same held-out PASSAGES (not targets),
through an OpenAI-compatible endpoint that accepts images (llama-server with the mmproj, or any
compatible server). Requests are the same ones the teacher receives (scripts/teacher.py).

    python eval/gate.py --root data/out/corpus --split eval --endpoint http://<host>:<port>/v1 --model stock
    python eval/gate.py data/out/compare/passages.jsonl --endpoint ... --model tuned

Judging is the application's own validator (rail-narrator-interpret-export check) plus the prompt
rules it does not test (rnmath.app_check). As in the app, an answer its validator refuses gets one
repair turn (the cleaned reply, then the app's RepairRequest); a cut-off answer is a failure and is
not repaired. If the repair is not accepted, the app (math-interpret/7, rail-narrator#109) speaks the
first answer refused for style alone ("speakable": too much notation, or up to twice too long);
each row's "spoken_attempt" says which attempt the app speaks (null: the rule reading). Rates
reported: the first answer accepted, the answer accepted after repair, and what the app would speak
(accepted or kept for style alone, and clean by the prompt rules), which the gate threshold applies to.
Neither judges meaning: read a sample by hand (--report writes every reply). Thresholds are
PROVISIONAL (config/train.toml).
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from teacher import _messages  # noqa: E402  (the same request builder as the teacher)

from rnmath import prompt  # noqa: E402
from rnmath.app_check import AppChecker, prompt_rule_problems, spoken_after_repair  # noqa: E402


def ask_full(endpoint: str, model: str, messages: list[dict], max_tokens: int, think: bool = False) -> dict:
    """One answer with its metadata: content, finish reason, the thinking (if the server returns it
    separately) and token usage. With think=True the model's thinking mode is on (Gemma 4)."""
    body = json.dumps({"model": model, "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens,
                       "chat_template_kwargs": {"enable_thinking": think}}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.load(r)
    choice = res["choices"][0]
    msg = choice["message"]
    return {"content": (msg.get("content") or "").strip(), "finish": choice.get("finish_reason") or "stop",
            "reasoning": (msg.get("reasoning_content") or "").strip(), "usage": res.get("usage", {})}


def ask(endpoint: str, model: str, messages: list[dict], max_tokens: int) -> tuple[str, str]:
    """The app's request with thinking off: (answer, finish reason)."""
    r = ask_full(endpoint, model, messages, max_tokens)
    return r["content"], r["finish"]


def load(args) -> list[tuple[dict, Path]]:
    """(record, image dir) for every passage with images."""
    files = sorted(args.root.glob("*/passages.jsonl")) if args.root else [args.passages]
    out = []
    for f in files:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("images") and (not args.split or r.get("split") == args.split):
                out.append((r, f.parent))
    if args.ids:
        wanted = set(args.ids.read_text().split())
        out = [(r, d) for r, d in out if r["id"] in wanted]
    if args.limit:
        out = out[: args.limit]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("passages", type=Path, nargs="?", help="a passages.jsonl of HELD-OUT documents")
    ap.add_argument("--root", type=Path, help="an export root instead: every */passages.jsonl under it")
    ap.add_argument("--split", default=None, help="keep only records with this split (use eval)")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--think", action="store_true",
                    help="thinking mode on (a model trained with thinking notes); raise --max-tokens to match")
    ap.add_argument("--no-think-repair", action="store_true",
                    help="with --think: thinking off for the repair turn only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", type=Path, default=None, help="only these passage ids (whitespace separated)")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    if bool(args.passages) == bool(args.root):
        sys.exit("give a passages file or --root, not both")
    if args.root and args.split != "eval":
        sys.exit("with --root, pass --split eval: the gate runs on held-out documents only")

    gate = tomllib.loads((ROOT / "config/train.toml").read_text(encoding="utf-8"))["gate"]
    jobs = load(args)
    checker = AppChecker()

    def judge(reply: str, finish: str, rec: dict) -> tuple[str, list[str], list[str], bool]:
        if finish != "stop":
            return reply, [f"cut off ({finish})"], [], False
        v = checker.verdict(reply, rec)
        return v["spoken"], v["problems"], prompt_rule_problems(v["spoken"], rec), v["speakable"]

    def run(job) -> dict:
        rec, data_dir = job
        messages = _messages(rec, data_dir)
        attempts = []
        try:
            for turn in range(2):
                think = args.think and not (turn == 1 and args.no_think_repair)
                res = ask_full(args.endpoint, args.model, messages, args.max_tokens, think)
                reply, finish = res["content"], res["finish"]
                spoken, app_p, rule_p, speakable = judge(reply, finish, rec)
                attempts.append({"reply": reply, "spoken": spoken, "finish": finish, "app_problems": app_p,
                                 "speakable": speakable, "rule_problems": rule_p, "reasoning": res["reasoning"],
                                 "completion_tokens": res["usage"].get("completion_tokens")})
                # The app repairs only what its own validator refused, and only a finished answer.
                if turn == 1 or not app_p or finish != "stop":
                    break
                messages = [*messages, {"role": "assistant", "content": spoken},
                            {"role": "user", "content": prompt.repair_request(app_p)}]
        except Exception as e:
            return {"id": rec["id"], "error": str(e)}
        return {"id": rec["id"], "kind": rec["kind"], "attempts": attempts,
                "spoken_attempt": spoken_after_repair(attempts)}

    stats, first_reasons, final_reasons, rows = Counter(), Counter(), Counter(), []

    def tally(counter: Counter, problems: list[str]) -> None:
        for p in problems:
            counter[p.split(":")[0].split(" (")[0].strip().rstrip(".")] += 1

    with ThreadPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(run, jobs), 1):
            rows.append(r)
            stats["n"] += 1
            if "error" in r:
                stats["request_failed"] += 1
                continue
            first, last = r["attempts"][0], r["attempts"][-1]
            first_p = first["app_problems"] + first["rule_problems"]
            last_p = last["app_problems"] + last["rule_problems"]
            k = r["spoken_attempt"]
            # What the app speaks: the accepted answer, else one kept for style alone, else nothing.
            spoken_p = (["rule reading"] if k is None
                        else r["attempts"][k]["rule_problems"])
            stats["first_passed"] += not first_p
            stats["accepted"] += not last_p
            stats["final_passed"] += not spoken_p
            stats["kept_for_style"] += k is not None and bool(r["attempts"][k]["app_problems"])
            stats["rule_reading"] += k is None
            stats["repaired"] += len(r["attempts"]) > 1
            tally(first_reasons, first_p)
            tally(final_reasons, last_p)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}: first {stats['first_passed'] / i:.1%}, "
                      f"after repair {stats['final_passed'] / i:.1%}", flush=True)
    checker.close()

    n = stats["n"] or 1
    first_rate, final_rate = stats["first_passed"] / n, stats["final_passed"] / n
    print(f"model {args.model}: n={stats['n']}  request failures={stats['request_failed']}  "
          f"repair turns={stats['repaired']}")
    print(f"  first answer passes            {first_rate:6.1%}")
    for reason, count in first_reasons.most_common():
        print(f"    broke '{reason}': {count}")
    print(f"  accepted after repair          {stats['accepted'] / n:6.1%}")
    print(f"  the app would speak            {final_rate:6.1%}  (gate >= {gate['min_pass_rate']:.0%}; "
          f"kept for style alone {stats['kept_for_style']}, rule readings {stats['rule_reading']})")
    for reason, count in final_reasons.most_common():
        print(f"    not accepted '{reason}': {count}")
    toks = sorted(r["attempts"][0]["completion_tokens"] for r in rows
                  if "attempts" in r and r["attempts"][0].get("completion_tokens") is not None)
    if toks:
        thought = [len(r["attempts"][0].get("reasoning", "").split()) for r in rows if "attempts" in r]
        print(f"  first-answer tokens generated: median {toks[len(toks) // 2]}, p90 {toks[9 * len(toks) // 10]}, "
              f"max {toks[-1]}; thinking words median {sorted(thought)[len(thought) // 2]}")
    # A server fault (seen with three llama-servers sharing the GPU, 2026-12-01) can turn answers
    # into runs of <unusedNN> tokens: report it, so it is never mistaken for model quality.
    degenerate = sum(any("<unused" in a["reply"] for a in r["attempts"]) for r in rows if "attempts" in r)
    if degenerate:
        print(f"  WARNING: {degenerate} answers contain <unused..> tokens (server fault? re-run alone)")
    print("PASS" if final_rate >= gate["min_pass_rate"] else "FAIL")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
