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
    generate-corpus  the same over every exported document of a split (train only), one rows file and
              one log per document under data/out/teacher/.
    merge     concatenate those rows into one training file.

Resuming: every answered passage is logged as it finishes, and a run skips passages already in its
log. A run stopped by Ctrl-C, a crash, or the account running out of credit (HTTP 402 stops the run
at once) continues where it stopped when the same command is run again.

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

from rnmath import app_check, prompt, symbols  # noqa: E402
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


class Fatal(Exception):
    """An error every later request would meet too (no credit, bad key): stop the run."""


# DeepSeek error codes (api-docs.deepseek.com/quick_start/error_codes).
FATAL_HTTP = {401: "authentication failed", 402: "insufficient balance", 403: "forbidden"}


def _balance(api_key: str) -> str:
    """The account balance (a free call), for the operator to compare with the estimate."""
    req = urllib.request.Request(BASE_URL + "/user/balance", headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
    except Exception as e:  # informative only
        return f"unknown ({e})"
    infos = ", ".join(f"{b.get('total_balance')} {b.get('currency')}" for b in data.get("balance_infos", []))
    return f"{infos or 'none'} (available: {data.get('is_available')})"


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
            if e.code in FATAL_HTTP:
                raise Fatal(f"HTTP {e.code} ({FATAL_HTTP[e.code]}): "
                            f"{e.read().decode(errors='replace')[:200]}") from e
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


def _judge(res: dict, rec: dict, checker: AppChecker) -> tuple[str, list[str], list[str], bool]:
    """(spoken, the app's problems, the prompt-rule problems, speakable) for one response."""
    if res["finish_reason"] != "stop":
        # The app counts a cut-off answer as a failure, not a shorter answer, and does not repair it.
        return res["content"], [f"cut off ({res['finish_reason']})"], [], False
    v = checker.verdict(res["content"], rec)
    return v["spoken"], v["problems"], app_check.prompt_rule_problems(v["spoken"], rec), v["speakable"]


def _target(attempts: list[dict], rec: dict) -> tuple[int | None, list[str]]:
    """(the attempt that becomes the target, the problems that keep it out; none if it is kept).

    The target is what the app speaks (operator's decision, 2026-12-01): the last answer if the
    app accepted it, else the first answer refused for style alone (math-interpret/7,
    rail-narrator#109; app_check.spoken_after_repair). It must also pass the prompt rules, and a
    repair must not drop the passage's symbols (operator's decision, 2026-11-30; rnmath.symbols).
    A student's first answer (teacher.py repair) is never a target. The symbol-loss problem is
    added to the attempt's rule_problems, so the log shows it.
    """
    k = app_check.spoken_after_repair(attempts)
    if k is None:
        return None, attempts[-1]["app_problems"] + attempts[-1]["rule_problems"]
    if k == 0 and attempts[0].get("source"):
        return None, ["the app would speak the student's own answer"]
    chosen = attempts[k]
    if k > 0:
        lost = symbols.symbol_loss_problem(attempts[0]["spoken"], chosen["spoken"], symbols.passage_text(rec))
        if lost and lost not in chosen["rule_problems"]:
            chosen["rule_problems"] = [*chosen["rule_problems"], lost]
    return k, list(chosen["rule_problems"])


def _done_ids(log_path: Path) -> set[str]:
    """Passages already answered (kept or dropped) in an earlier run; failed requests are retried."""
    if not log_path.exists():
        return set()
    done = set()
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            if "error" not in row:
                done.add(row["id"])
    return done


def _make_row(rec: dict, data_dir: Path, out_path: Path, attempts: list[dict], meta: dict) -> dict:
    """A training row: the passage, its final answer as the app speaks it, and how it was made.

    `attempts` ends at the target (attempts[:k + 1] for _target's k): a first answer kept after a
    failed repair is a plain first-answer row, with no repair turn."""
    # Image paths are written relative to the OUTPUT file, where train_vlm.py resolves them.
    images = [os.path.relpath(data_dir / rel, out_path.parent) for rel in rec.get("images", [])]
    row = {**rec, "images": images, "target": attempts[-1]["spoken"], **meta}
    if len(attempts) > 1:
        row["first_reply"] = attempts[0]["spoken"]
        row["first_problems"] = attempts[0]["app_problems"]
    return row


def _run(jobs: list[tuple[dict, Path, Path, Path]], args, api_key: str) -> int:
    """Teach every (record, data_dir, out_path, log_path) job; returns the exit status.

    Rows and log lines are appended as each passage finishes, so a stopped run loses nothing: run
    the same command again and it continues (passages already in a log are skipped). A first answer
    the app refuses gets the app's repair message once (thinking as before, as the app does). A row
    is kept only if the app accepts the final answer AND it passes the prompt rules the app does not
    test. The target is the answer as the app would speak it; the student learns to give it first time.
    """
    guidance = args.guidance.read_text(encoding="utf-8") if args.guidance else None
    guidance_id = (f"{args.guidance.stem}@{hashlib.sha256(guidance.encode()).hexdigest()[:12]}"
                   if guidance else None)
    reasons, totals, outcome = Counter(), Counter(), Counter()
    lock = threading.Lock()
    stop = threading.Event()
    fatal: list[str] = []
    checker = AppChecker()

    def add_usage(res: dict) -> None:
        with lock:
            for k in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens"):
                totals[k] += res["usage"].get(k, 0)
            totals["reasoning_tokens"] += (res["usage"].get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0)
            totals["cost"] += _usage_cost(res["usage"])
            totals["calls"] += 1

    def work(job) -> dict:
        rec, data_dir = job[0], job[1]
        # A fifth element is a student's refused first attempt (teacher.py repair): the teacher then
        # answers only the app's repair turn for the student's answer, once, as the app would ask it.
        student = job[4] if len(job) > 4 else None
        if stop.is_set():
            return {"rec": rec, "skip": True}
        if not rec.get("images"):
            return {"rec": rec, "error": "no image"}
        messages = _teacher_messages(rec, data_dir, guidance)
        attempts = []
        turns = 2
        if student:
            attempts.append(student)
            messages = [*messages, {"role": "assistant", "content": student["spoken"]},
                        {"role": "user", "content": prompt.repair_request(student["app_problems"])}]
            turns = 1
        try:
            for turn in range(turns):
                res = _call(messages, api_key, args.thinking, args.max_tokens)
                add_usage(res)
                spoken, app_problems, rule_problems, speakable = _judge(res, rec, checker)
                attempts.append({"reply": res["content"], "spoken": spoken, "app_problems": app_problems,
                                 "speakable": speakable, "rule_problems": rule_problems, "finish_reason": res["finish_reason"],
                                 "model": res["model"], "usage": res["usage"], "seconds": res["seconds"],
                                 "reasoning": res["reasoning"]})
                # The app repairs only what its own validator refused, and only a finished answer.
                if turn == turns - 1 or not app_problems or res["finish_reason"] != "stop":
                    break
                messages = [*messages, {"role": "assistant", "content": spoken},
                            {"role": "user", "content": prompt.repair_request(app_problems)}]
        except Fatal as e:
            if not stop.is_set():
                fatal.append(str(e))
            stop.set()
            return {"rec": rec, "skip": True}  # not logged: retried on the next run
        except Exception as e:  # network or rate limit after retries: logged, retried on the next run
            print(f"{rec['id']}: request failed: {e}", file=sys.stderr)
            return {"rec": rec, "error": "request failed"}
        return {"rec": rec, "attempts": attempts}

    files: dict[Path, object] = {}

    def handle(path: Path):
        if path not in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            files[path] = path.open("a", encoding="utf-8")
        return files[path]

    kept = skipped = 0
    t0 = time.monotonic()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for i, (job, r) in enumerate(zip(jobs, pool.map(work, jobs), strict=True), 1):
                rec, data_dir, out_path, log_path = job[:4]
                if r.get("skip"):
                    skipped += 1
                    continue
                log = handle(log_path)
                if "error" in r:
                    reasons[r["error"]] += 1
                    log.write(json.dumps({"id": rec["id"], "error": r["error"]}) + "\n")
                    log.flush()
                    continue
                attempts = r["attempts"]
                k, problems = _target(attempts, rec)
                final = attempts[-1 if k is None else k]
                repaired = k is not None and k > 0
                kept_for_style = k is not None and bool(final["app_problems"])
                outcome[("repaired " if repaired else "first ") + ("kept for style " if kept_for_style else "")
                        + ("kept" if not problems else "dropped")] += 1
                meta = {"teacher": MODEL, "teacher_model": final["model"], "thinking": args.thinking,
                        "guidance": guidance_id, "repaired": repaired, "spoken_attempt": k,
                        "kept_for_style": kept_for_style,
                        "usage": [a["usage"] for a in attempts], "prompt_version": prompt.VERSION}
                if attempts[0].get("source"):
                    meta["first_source"] = attempts[0]["source"]
                if not problems:
                    out = handle(out_path)
                    out.write(json.dumps(_make_row(rec, data_dir, out_path, attempts[:k + 1], meta),
                                         ensure_ascii=False) + "\n")
                    out.flush()
                    kept += 1
                else:
                    for p in problems:
                        reasons[p.split(":")[0].split(" (")[0].strip().rstrip(".")] += 1
                # The log line is the resume marker: written after the row, so a crash between the
                # two re-asks the passage rather than losing it.
                log.write(json.dumps({"id": rec["id"], "attempts": attempts, "kept": not problems, **meta},
                                     ensure_ascii=False) + "\n")
                log.flush()
                if i % 200 == 0:
                    rate = (time.monotonic() - t0) / i
                    print(f"  {i}/{len(jobs)}: kept {kept}; ${totals['cost']:.2f} at peak so far; "
                          f"about {rate * (len(jobs) - i) / 60:.0f} min left", file=sys.stderr)
    finally:
        for f in files.values():
            f.close()
        checker.close()
    answered = sum(outcome.values())
    print(f"kept {kept} of {answered} answered; {dict(outcome)}; dropped {dict(reasons)}", file=sys.stderr)
    print(f"tokens: {dict((k, v) for k, v in totals.items() if k != 'cost')}; "
          f"cost ${totals['cost']:.4f} at peak (${totals['cost'] / 2:.4f} off-peak), "
          f"${totals['cost'] / max(1, answered):.6f} per passage at peak", file=sys.stderr)
    if fatal:
        print(f"STOPPED: {fatal[0]}\n{skipped} passages not sent. Fix the cause (top up the balance, "
              f"check the key) and run the same command again: it continues where it stopped.",
              file=sys.stderr)
        return 3
    if reasons["request failed"]:
        print(f"{reasons['request failed']} requests failed; run the same command again to retry them.",
              file=sys.stderr)
    return 0


def cmd_generate(args) -> None:
    records = _load(args.passages)
    if args.ids:
        wanted = set(args.ids.read_text().split())
        records = [r for r in records if r["id"] in wanted]
    if args.limit:
        records = records[: args.limit]
    log_path = args.log_all or args.out.with_suffix(".log.jsonl")
    done = _done_ids(log_path)
    jobs = [(r, args.passages.parent, args.out, log_path) for r in records if r["id"] not in done]
    if done:
        print(f"resuming: {len(done)} passages already answered, {len(jobs)} to go", file=sys.stderr)
    sys.exit(_run(jobs, args, _api_key()))


def cmd_generate_corpus(args) -> None:
    """Teach every exported document of one split; per-document rows and logs; resumable."""
    if args.split != "train" and not args.allow_split:
        sys.exit(f"refusing split {args.split!r}: only train documents go to the teacher "
                 f"(pass --allow-split to override deliberately).")
    jobs, docs, already = [], 0, 0
    for man in sorted(args.root.glob("*/manifest.json")):
        doc_dir = man.parent
        records = [r for r in _load(doc_dir / "passages.jsonl") if r.get("split") == args.split]
        if not records:
            continue
        docs += 1
        out_path = args.out_dir / f"{doc_dir.name}.jsonl"
        log_path = args.out_dir / f"{doc_dir.name}.log.jsonl"
        done = _done_ids(log_path)
        already += len(done)
        jobs += [(r, doc_dir, out_path, log_path) for r in records if r["id"] not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    api_key = _api_key()
    est = len(jobs) * 0.0011
    print(f"{docs} {args.split} documents exported in {args.root}; {already} passages already answered, "
          f"{len(jobs)} to send (about ${est:.0f} at peak, ${est / 2:.0f} off-peak). "
          f"Balance: {_balance(api_key)}", file=sys.stderr)
    if args.dry_run or not jobs:
        return
    sys.exit(_run(jobs, args, api_key))


def cmd_refilter(args) -> None:
    """Rebuild every document's rows from its log under the current prompt rules. No API call.

    The app's verdicts are stored in the log and kept as they are (re-judge with the current tool
    first if it moved); the prompt-rule checks (rnmath.app_check.prompt_rule_problems) and the
    target choice (_target) are applied again. Logs from before math-interpret/7 have no
    "speakable", so no first answer is kept for style alone from them.
    """
    before = after = 0
    changed = Counter()
    for log_path in sorted(args.out_dir.glob("*.log.jsonl")):
        doc = log_path.name[: -len(".log.jsonl")]
        doc_dir = args.root / doc
        recs = {r["id"]: r for r in _load(doc_dir / "passages.jsonl")}
        out_path = args.out_dir / f"{doc}.jsonl"
        before += len(_load(out_path)) if out_path.exists() else 0
        rows = []
        for entry in _load(log_path):
            if "error" in entry:
                continue
            attempts = entry["attempts"]
            rec = recs[entry["id"]]
            old_rules = {i: a["rule_problems"] for i, a in enumerate(attempts)}
            for a in attempts:
                if a.get("finish_reason", "stop") == "stop":
                    a["rule_problems"] = app_check.prompt_rule_problems(a["spoken"], rec)
            k, problems = _target(attempts, rec)
            if problems or k is None:
                continue
            if not entry["kept"]:
                changed["re-admitted: " + ", ".join(sorted({p.split(":")[0] for p in old_rules[k]}))] += 1
            meta = {key: entry[key] for key in ("teacher", "teacher_model", "thinking", "guidance",
                                                "usage", "prompt_version")}
            meta |= {"repaired": k > 0, "spoken_attempt": k,
                     "kept_for_style": bool(attempts[k]["app_problems"])}
            rows.append(_make_row(rec, doc_dir, out_path, attempts[:k + 1], meta))
        out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        after += len(rows)
    print(f"rows: {before} -> {after}; {dict(changed)}", file=sys.stderr)


def cmd_merge(args) -> None:
    """Concatenate per-document rows into one training file, image paths re-based to it."""
    n = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for f in sorted(args.out_dir.glob("*.jsonl")):
            if f.name.endswith(".log.jsonl"):
                continue
            for row in _load(f):
                if row.get("split") != args.split:
                    sys.exit(f"{f}: row {row['id']} has split {row.get('split')!r}, not {args.split!r}")
                row["images"] = [os.path.relpath((f.parent / rel).resolve(), args.out.parent.resolve())
                                 for rel in row["images"]]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} rows -> {args.out}", file=sys.stderr)


def cmd_repair(args) -> None:
    """The teacher's repair of the STUDENT's refused first answers (on-policy repair data).

    Reads scripts/student_pass.py output, keeps answers the app refused (finished, with the app's
    own problems), and asks the teacher the app's repair turn for each: the app request (with
    teacher-only guidance), the student's cleaned answer, the app's RepairRequest. Rows are kept
    only if the teacher's repair passes the app and the prompt rules; first_reply is the student's.
    Train split only. Resumable through the log, like generate.
    """
    student = [json.loads(ln) for ln in args.student.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refused = {s["id"]: s for s in student
               if s.get("finish") == "stop" and s.get("app_problems")}
    records = {}
    for f in sorted(args.root.glob("*/passages.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r["id"] in refused:
                if r.get("split") != "train":
                    sys.exit(f"{r['id']} is not a train passage: refusing")
                records[r["id"]] = (r, f.parent)
    log_path = args.out.with_suffix(".log.jsonl")
    done = _done_ids(log_path)
    jobs = []
    for i, s in refused.items():
        if i in done or i not in records:
            continue
        first = {"reply": s["reply"], "spoken": s["spoken"], "app_problems": s["app_problems"],
                 "rule_problems": s.get("rule_problems", []), "finish_reason": "stop",
                 "model": args.student_model, "usage": {}, "seconds": 0, "reasoning": "",
                 "source": f"student:{args.student_model}"}
        rec, d = records[i]
        jobs.append((rec, d, args.out, log_path, first))
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(refused)} refused student answers; {len(done)} already repaired; {len(jobs)} to send",
          file=sys.stderr)
    sys.exit(_run(jobs, args, _api_key()))


def _teacher_args(g) -> None:
    g.add_argument("--thinking", choices=THINKING, required=True,
                   help="off, or the reasoning effort; required so the mode is never a silent default")
    g.add_argument("--max-tokens", type=int, default=None,
                   help="default 600 with thinking off, 16000 with thinking on")
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--guidance", type=Path, default=None,
                   help="teacher-only guidance appended to the system text (config/teacher-guidance/)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("passages", type=Path)
    p.add_argument("--thinking", choices=THINKING, default="off")
    g = sub.add_parser("generate", help="one passages.jsonl; resumable through its log")
    g.add_argument("passages", type=Path)
    g.add_argument("out", type=Path)
    _teacher_args(g)
    g.add_argument("--ids", type=Path, default=None, help="file of passage ids to send (whitespace separated)")
    g.add_argument("--log-all", type=Path, default=None,
                   help="log of every answer, kept or not (default <out>.log.jsonl); also the resume record")
    c = sub.add_parser("generate-corpus", help="every exported document of a split; resumable")
    c.add_argument("root", type=Path, help="export root (rail-narrator-interpret-export --out)")
    c.add_argument("--out-dir", type=Path, default=ROOT / "data/out/teacher")
    c.add_argument("--split", default="train")
    c.add_argument("--allow-split", action="store_true", help=argparse.SUPPRESS)
    c.add_argument("--dry-run", action="store_true", help="count, estimate and show the balance; send nothing")
    _teacher_args(c)
    rf = sub.add_parser("refilter", help="rebuild rows from the logs under the current prompt rules; no API call")
    rf.add_argument("root", type=Path, help="export root")
    rf.add_argument("--out-dir", type=Path, default=ROOT / "data/out/teacher")
    rp = sub.add_parser("repair", help="the teacher's repair of a student's refused answers; resumable")
    rp.add_argument("student", type=Path, help="scripts/student_pass.py output")
    rp.add_argument("out", type=Path, help="rows file; put it beside the other training files")
    rp.add_argument("--root", type=Path, required=True, help="export root the student answered")
    rp.add_argument("--student-model", required=True, help="name recorded as the first answer's source")
    _teacher_args(rp)
    m = sub.add_parser("merge", help="per-document rows -> one training file")
    m.add_argument("out", type=Path)
    m.add_argument("--out-dir", type=Path, default=ROOT / "data/out/teacher")
    m.add_argument("--split", default="train")
    args = ap.parse_args()
    {"probe": cmd_probe, "generate": cmd_generate, "generate-corpus": cmd_generate_corpus,
     "refilter": cmd_refilter, "merge": cmd_merge, "repair": cmd_repair}[args.cmd](args)


if __name__ == "__main__":
    main()
