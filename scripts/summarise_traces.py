"""Short thinking for the student: the teacher condenses its own reasoning trace for a training row.

The student is to think briefly before answering (Gemma 4's thinking channel). The teacher's raw
traces are long (median ~370 tokens) and sometimes quote the teacher-only guidance, which must not
reach training. This asks the teacher (thinking off) to condense a row's trace into terse caveman-style notes
about THIS passage only: what the symbols are, how they are said, what the expression means. A
summary that mentions instructions, guidance or rules is refused, so guidance cannot leak through.

Inputs are the teacher's logs (the trace) and the training rows (passage and final answer); the
output adds `thinking` to each row it can, written beside the rows (images stay resolvable).

    obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/summarise_traces.py \
        data/out/targets-train.jsonl data/out/targets-train-thinking.jsonl --limit 20
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import teacher  # noqa: E402

PROMPT = """Below is a passage from a mathematical paper, the spoken narration that was finally \
given for it, and the private working notes that led to that narration.

Condense the working notes into caveman-style notes: 15 to 60 words, terse fragments, no \
articles, no filler, no full sentences needed. Symbols, arrows and abbreviations are fine (these \
notes are never spoken). Keep only decisions about this passage itself: what each symbol or \
expression is, how it is said aloud, what it means, which reading of an unclear or garbled symbol \
is right and why. Example style: "δ = delta, pos int. (3,4,5) -> three four five. 3δ -> three \
delta. eq num (1) -> 'formulas above'. keep sentence order." Do not mention instructions, \
guidance, rules, prompts, a task or a user; do not restate the narration. Output only the notes.

PASSAGE (text layer, may be garbled):
{text}

FORMULAS (from a formula reader, may be wrong):
{formulas}

NARRATION GIVEN:
{target}

WORKING NOTES:
{trace}"""

# A summary that still refers to the instructions it was written under is refused.
META = re.compile(r"\b(guidance|instruction|instructions|rules?|prompt|the task|they say|"
                  r"the user|we are told|told to|asked to|system)\b", re.IGNORECASE)


def _trigrams(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def copies_answer(note: str, target: str, limit: float = 0.5) -> bool:
    """True if most of the note's word trigrams are the narration's: a restatement, not thinking."""
    t = _trigrams(note)
    return bool(t) and len(t & _trigrams(target)) / len(t) > limit


def traces() -> dict[str, str]:
    """passage id -> the teacher's reasoning for the answer that became the target."""
    out = {}
    for f in glob.glob(str(ROOT / "data/out/teacher*/*.log.jsonl")):
        for ln in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r.get("kept") and r.get("attempts"):
                t = r["attempts"][-1].get("reasoning") or ""
                if t:
                    out[r["id"]] = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-trace-chars", type=int, default=12000)
    args = ap.parse_args()
    if args.out.parent.resolve() != args.rows.parent.resolve():
        sys.exit("write beside the rows: image paths are relative to them")

    key = teacher._api_key()
    tr = traces()
    rows = [json.loads(ln) for ln in args.rows.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done = set()
    if args.out.exists():
        done = {json.loads(ln)["id"] for ln in args.out.read_text(encoding="utf-8").splitlines() if ln.strip()}
    jobs = [r for r in rows if r["id"] in tr and r["id"] not in done
            and not r.get("repaired") and len(tr[r["id"]]) <= args.max_trace_chars]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(rows)} rows, {len(tr)} with a trace; {len(done)} done; {len(jobs)} to summarise", file=sys.stderr)

    cost = 0.0

    def one(r):
        formulas = "\n".join(f.get("latex", "") if isinstance(f, dict) else (f or "")
                             for f in r.get("formulas") or []) or "(none)"
        msg = PROMPT.format(text=r["text_layer"][:3000], formulas=formulas[:3000],
                            target=r["target"], trace=tr[r["id"]])
        res = teacher._call([{"role": "user", "content": msg}], key, "off", 400)
        return r, res

    kept = refused = 0
    with args.out.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        for r, res in pool.map(one, jobs):
            cost += teacher._usage_cost(res["usage"])
            note = " ".join(res["content"].split())
            words = len(note.split())
            if (res["finish_reason"] != "stop" or META.search(note) or not 8 <= words <= 80
                    or copies_answer(note, r["target"])):
                refused += 1
                continue
            out.write(json.dumps({**r, "thinking_note": note, "thinking_note_source": "teacher summary of its trace"},
                                 ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}, refused {refused}; ${cost:.4f} at peak (${cost / 2:.4f} off-peak)", file=sys.stderr)


if __name__ == "__main__":
    main()
