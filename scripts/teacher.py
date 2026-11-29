"""Teacher pass with DeepSeek: exported passages in, validated narrations out.

The key is read from the environment only. Run it through obsidian-keys so that only this process
gets it:

    ~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- \
        .venv/bin/python scripts/teacher.py probe data/out/export-<name>/passages.jsonl

Subcommands:
    probe     send ONE passage with its image, print whether the endpoint accepts images and what
              it answered. Makes exactly one paid call. Run this before any generation.
    generate  send every passage as the app would (one repair turn when the app's validator refuses),
              keep only answers the app accepts that also pass the prompt rules; write training rows.

Thinking: deepseek-flash thinks by default (effort high), ignores temperature while thinking, and bills
reasoning as output. --thinking sets the mode explicitly (off, low, high, max) and is recorded on
every row. --workers sends requests concurrently (Flash allows 2500). Each row records the model
version the server reports, finish_reason and token usage; --log-all also keeps rejected replies.

Requests are the exact ones the app builds (rnmath.prompt), with images as base64 data URIs, the
same shape rail-narrator sends (MathInterpreter.cs, image_url parts before the text).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath import app_check, prompt  # noqa: E402
from rnmath.app_check import AppChecker  # noqa: E402

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"  # DeepSeek's current Flash model id; verify with the probe before use
KEY_ENV = "DEEPSEEK_API_KEY"
THINKING = ("off", "low", "high", "max")
# USD per 1M tokens at peak (api-docs.deepseek.com/quick_start/pricing, read 2026-11-29). Off-peak is half.
PRICE_PEAK = {"hit": 0.006, "miss": 0.30, "out": 1.20}


def _messages(record: dict, data_dir: Path) -> list[dict]:
    """The app's request: system text, then a user turn with the crops first, then the text."""
    user_parts = []
    for rel in record.get("images", []):
        png = (data_dir / rel).read_bytes()
        user_parts.append({"type": "image_url",
                           "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
    user_parts.append({"type": "text", "text": prompt.build_user_text_from_record(record)})
    return [{"role": "system", "content": prompt.SYSTEM}, {"role": "user", "content": user_parts}]


def _teacher_messages(record: dict, data_dir: Path, guidance: str | None) -> list[dict]:
    """The app's request, with optional teacher-only guidance appended to the system text.

    The student and the gate always see the plain app request (_messages); guidance only shapes
    the targets. It goes after the app text so the shared prefix stays cacheable.
    """
    msgs = _messages(record, data_dir)
    if guidance:
        msgs[0] = {"role": "system", "content": prompt.SYSTEM + "\n\n" + guidance.strip()}
    return msgs


def _body(messages: list[dict], thinking: str, max_tokens: int | None) -> dict:
    body = {"model": MODEL, "messages": messages, "stream": False}
    if thinking == "off":
        body.update(thinking={"type": "disabled"}, temperature=0, max_tokens=max_tokens or 600)
    else:
        # temperature is ignored while thinking. The cap must leave room for the reasoning.
        body.update(thinking={"type": "enabled"}, reasoning_effort=thinking,
                    max_tokens=max_tokens or 16000)
    return body


def _call(messages: list[dict], api_key: str, thinking: str = "off",
          max_tokens: int | None = None) -> dict:
    """One chat completion. Retries rate limits and server errors; returns content and metadata."""
    data = json.dumps(_body(messages, thinking, max_tokens)).encode()
    for attempt in range(6):
        req = urllib.request.Request(BASE_URL + "/chat/completions", data=data, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 5:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < 5:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise
    choice = resp["choices"][0]
    msg = choice["message"]
    return {"content": (msg.get("content") or "").strip(),
            "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": choice.get("finish_reason"),
            "model": resp.get("model"),
            "usage": resp.get("usage") or {},
            "seconds": round(time.monotonic() - t0, 1)}


def _usage_cost(usage: dict, price: dict = PRICE_PEAK) -> float:
    hit = usage.get("prompt_cache_hit_tokens", 0)
    miss = usage.get("prompt_cache_miss_tokens", usage.get("prompt_tokens", 0) - hit)
    return (hit * price["hit"] + miss * price["miss"] + usage.get("completion_tokens", 0) * price["out"]) / 1e6


def _api_key() -> str:
    key = os.environ.get(KEY_ENV)
    if not key:
        sys.exit(f"{KEY_ENV} is not set. Run this through: obsidian-keys run {KEY_ENV} -- <command>")
    return key


def _load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def cmd_probe(args) -> None:
    records = _load(args.passages)
    rec = next(r for r in records if r.get("images"))
    data_dir = args.passages.parent
    try:
        res = _call(_messages(rec, data_dir), _api_key(), thinking=args.thinking)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        print(f"HTTP {e.code}: {body}")
        print("The endpoint did not accept this request. Check the model id and whether it takes images.")
        sys.exit(1)
    reply = res["content"]
    print(f"accepted: {MODEL} (served as {res['model']}, thinking {args.thinking}) returned "
          f"{len(reply)} characters for a passage with {len(rec['images'])} image(s); "
          f"finish {res['finish_reason']}, usage {res['usage']}, {res['seconds']}s, "
          f"~${_usage_cost(res['usage']):.5f} at peak.")
    print("--- reply (first 400 characters) ---")
    print(reply[:400])


def _judge(res: dict, rec: dict, checker: AppChecker) -> tuple[str, list[str], list[str]]:
    """(spoken, the app's problems, the prompt-rule problems) for one response."""
    if res["finish_reason"] != "stop":
        # The app counts a cut-off answer as a failure, not a shorter answer, and does not repair it.
        return res["content"], [f"cut off ({res['finish_reason']})"], []
    v = checker.verdict(res["content"], rec)
    return v["spoken"], v["problems"], app_check.prompt_rule_problems(v["spoken"], rec)


def cmd_generate(args) -> None:
    """Ask the teacher as the app would, with the app's one repair turn; keep what the app accepts.

    A first answer the app's validator refuses gets the app's repair message once (thinking as
    before, as the app does). A row is kept only if the final answer is accepted by the app AND
    passes the prompt rules the app does not test. The target is the answer as the app would
    speak it (its cleaning applied); the student learns to give it first time.
    """
    records = _load(args.passages)
    if args.ids:
        wanted = set(args.ids.read_text().split())
        records = [r for r in records if r["id"] in wanted]
    if args.limit:
        records = records[: args.limit]
    api_key = _api_key()
    data_dir = args.passages.parent
    guidance = args.guidance.read_text(encoding="utf-8") if args.guidance else None
    guidance_id = (f"{args.guidance.stem}@{hashlib.sha256(guidance.encode()).hexdigest()[:12]}"
                   if guidance else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reasons, totals, outcome = Counter(), Counter(), Counter()
    lock = threading.Lock()
    checker = AppChecker()

    def add_usage(res: dict) -> None:
        with lock:
            for k in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens"):
                totals[k] += res["usage"].get(k, 0)
            totals["reasoning_tokens"] += (res["usage"].get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0)
            totals["cost"] += _usage_cost(res["usage"])
            totals["calls"] += 1

    def work(rec: dict) -> dict:
        if not rec.get("images"):
            return {"rec": rec, "error": "no image"}
        messages = _teacher_messages(rec, data_dir, guidance)
        attempts = []
        try:
            for turn in range(2):
                res = _call(messages, api_key, args.thinking, args.max_tokens)
                add_usage(res)
                spoken, app_problems, rule_problems = _judge(res, rec, checker)
                attempts.append({"reply": res["content"], "spoken": spoken, "app_problems": app_problems,
                                 "rule_problems": rule_problems, "finish_reason": res["finish_reason"],
                                 "model": res["model"], "usage": res["usage"], "seconds": res["seconds"],
                                 "reasoning": res["reasoning"]})
                # The app repairs only what its own validator refused, and only a finished answer.
                if turn == 1 or not app_problems or res["finish_reason"] != "stop":
                    break
                messages = [*messages, {"role": "assistant", "content": spoken},
                            {"role": "user", "content": prompt.repair_request(app_problems)}]
        except Exception as e:  # network, auth, rate limit after retries: count and move on
            print(f"{rec['id']}: request failed: {e}", file=sys.stderr)
            return {"rec": rec, "error": "request failed", "attempts": attempts}
        return {"rec": rec, "attempts": attempts}

    kept = 0
    log_all = args.log_all.open("w", encoding="utf-8") if args.log_all else None
    with args.out.open("w", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(work, records):
            rec = r["rec"]
            if "error" in r:
                reasons[r["error"]] += 1
                continue
            attempts = r["attempts"]
            final = attempts[-1]
            problems = final["app_problems"] + final["rule_problems"]
            repaired = len(attempts) > 1
            outcome[("repaired " if repaired else "first ") + ("kept" if not problems else "dropped")] += 1
            meta = {"teacher": MODEL, "teacher_model": final["model"], "thinking": args.thinking,
                    "guidance": guidance_id, "repaired": repaired,
                    "usage": [a["usage"] for a in attempts], "prompt_version": prompt.VERSION}
            if log_all:
                log_all.write(json.dumps({"id": rec["id"], "attempts": attempts, "kept": not problems, **meta},
                                         ensure_ascii=False) + "\n")
            if problems:
                for p in problems:
                    reasons[p.split(":")[0].split(" (")[0].strip().rstrip(".")] += 1
                continue
            # Image paths are written relative to the OUTPUT file, which is where train_vlm.py resolves them.
            images = [os.path.relpath(data_dir / rel, args.out.parent) for rel in rec.get("images", [])]
            row = {**rec, "images": images, "target": final["spoken"], **meta}
            if repaired:
                row["first_reply"] = attempts[0]["spoken"]
                row["first_problems"] = attempts[0]["app_problems"]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    checker.close()
    if log_all:
        log_all.close()
    n = max(1, len(records) - reasons["no image"] - reasons["request failed"])
    print(f"kept {kept} / {len(records)}; {dict(outcome)}; dropped {dict(reasons)}", file=sys.stderr)
    print(f"tokens: {dict((k, v) for k, v in totals.items() if k != 'cost')}; "
          f"cost ${totals['cost']:.4f} at peak (${totals['cost'] / 2:.4f} off-peak), "
          f"${totals['cost'] / n:.6f} per passage at peak", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("passages", type=Path)
    p.add_argument("--thinking", choices=THINKING, default="off")
    g = sub.add_parser("generate")
    g.add_argument("passages", type=Path)
    g.add_argument("out", type=Path)
    g.add_argument("--thinking", choices=THINKING, required=True,
                   help="off, or the reasoning effort; required so the mode is never a silent default")
    g.add_argument("--max-tokens", type=int, default=None,
                   help="default 600 with thinking off, 16000 with thinking on")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--guidance", type=Path, default=None,
                   help="teacher-only guidance appended to the system text (config/teacher-guidance/)")
    g.add_argument("--ids", type=Path, default=None, help="file of passage ids to send (whitespace separated)")
    g.add_argument("--log-all", type=Path, default=None,
                   help="also write every reply, kept or not, with its problems and reasoning")
    args = ap.parse_args()
    {"probe": cmd_probe, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()
