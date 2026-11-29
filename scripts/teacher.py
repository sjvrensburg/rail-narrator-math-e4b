"""Teacher pass with DeepSeek: exported passages in, validated narrations out.

The key is read from the environment only. Run it through obsidian-keys so that only this process
gets it:

    ~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- \
        .venv/bin/python scripts/teacher.py probe data/out/export-garch/passages.jsonl

Subcommands:
    probe     send ONE passage with its image, print whether the endpoint accepts images and what
              it answered. Makes exactly one paid call. Run this before any generation.
    generate  send every passage, keep only narrations that pass speech_check, write training rows.

Requests are the exact ones the app builds (rnmath.prompt), with images as base64 data URIs, the
same shape rail-narrator sends (MathInterpreter.cs, image_url parts before the text).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath import prompt, speech_check  # noqa: E402

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"  # DeepSeek's current Flash model id; verify with the probe before use
KEY_ENV = "DEEPSEEK_API_KEY"


def _messages(record: dict, data_dir: Path) -> list[dict]:
    """The app's request: system text, then a user turn with the crops first, then the text."""
    user_parts = []
    for rel in record.get("images", []):
        png = (data_dir / rel).read_bytes()
        user_parts.append({"type": "image_url",
                           "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
    user_parts.append({"type": "text", "text": prompt.build_user_text_from_record(record)})
    return [{"role": "system", "content": prompt.SYSTEM}, {"role": "user", "content": user_parts}]


def _call(messages: list[dict], api_key: str, max_tokens: int = 600) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.load(r)
    return data["choices"][0]["message"]["content"] or ""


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
        reply = _call(_messages(rec, data_dir), _api_key(), max_tokens=300)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        print(f"HTTP {e.code}: {body}")
        print("The endpoint did not accept this request. Check the model id and whether it takes images.")
        sys.exit(1)
    print(f"accepted: model {MODEL} returned {len(reply)} characters for a passage with "
          f"{len(rec['images'])} image(s).")
    print("--- reply (first 400 characters) ---")
    print(reply[:400])


def cmd_generate(args) -> None:
    records = _load(args.passages)
    if args.limit:
        records = records[: args.limit]
    api_key = _api_key()
    data_dir = args.passages.parent
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept, reasons = 0, Counter()
    with args.out.open("w", encoding="utf-8") as out:
        for rec in records:
            if not rec.get("images"):
                reasons["no image"] += 1
                continue
            messages = _messages(rec, data_dir)
            try:
                reply = _call(messages, api_key).strip()
            except Exception as e:  # network, auth, rate limit: count and move on
                reasons["request failed"] += 1
                print(f"{rec['id']}: request failed: {e}", file=sys.stderr)
                time.sleep(2)
                continue
            problems = speech_check.problems(reply, display_equation=rec["kind"] == "DisplayEquation",
                                             text_layer=rec["text_layer"])
            if problems:
                for p in problems:
                    reasons[p.split(":")[0].split(" (")[0]] += 1
                continue
            # Image paths are written relative to the OUTPUT file, which is where train_vlm.py resolves them.
            images = [os.path.relpath(data_dir / rel, args.out.parent) for rel in rec.get("images", [])]
            row = {**rec, "images": images, "target": reply, "teacher": MODEL, "prompt_version": prompt.VERSION}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept} / {len(records)}; dropped {dict(reasons)}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("passages", type=Path)
    g = sub.add_parser("generate")
    g.add_argument("passages", type=Path)
    g.add_argument("out", type=Path)
    g.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    {"probe": cmd_probe, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()
