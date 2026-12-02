"""Quality of speculative-decoding outputs, without requiring them to equal the baseline's.

llama.cpp issue #25618: speculation (draft-mtp / draft-model) can change greedy output on quantized targets
(batch non-invariance: verifying several tokens runs other kernels than decoding one), so text identity is not the
test. For each data/out/spec/<name>-<mode>-w<k>.jsonl this reports, against <name>-base-w<k>.jsonl:
the share of answers identical, the mean word-level similarity (difflib ratio), the share the app's validator
accepts or would speak (speakable), and the mean answer length in words. A mode is safe when its acceptance matches
the baseline's and its answers stay close; a blind meaning check settles the rest.

    .venv/bin/python scripts/spec_quality.py e4b-r5
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath.app_check import AppChecker  # noqa: E402


def main() -> None:
    name = sys.argv[1]
    spec = ROOT / "data/out/spec"
    recs = {}
    for f in (ROOT / "data/out/corpus-v7").glob("*/passages.jsonl"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            recs[r["id"]] = r
    rows = lambda p: {json.loads(ln)["id"]: json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()}  # noqa: E731
    print(f"{'run':28s} {'n':>4s} {'identical':>9s} {'similar':>8s} {'accepted':>8s} {'speakable':>9s} {'words':>6s} {'req tok/s':>10s}")
    with AppChecker() as chk:
        for w in (1, 4):
            base_p = spec / f"{name}-base-w{w}.jsonl"
            if not base_p.exists():
                continue
            base = rows(base_p)
            for p in sorted(spec.glob(f"{name}-*-w{w}.jsonl")):
                cur = rows(p)
                ids = [i for i in cur if i in base]
                same = sum(cur[i]["content"] == base[i]["content"] for i in ids)
                sim = sum(difflib.SequenceMatcher(None, cur[i]["content"].split(), base[i]["content"].split()).ratio()
                          for i in ids) / max(1, len(ids))
                v = [chk.verdict(cur[i]["content"], recs[i]) for i in ids]
                acc = sum(x["accepted"] for x in v)
                spk = sum(x["speakable"] for x in v)
                words = sum(len(cur[i]["content"].split()) for i in ids) / max(1, len(ids))
                secs = sum(cur[i]["seconds"] for i in ids)
                toks = sum(cur[i]["tokens"] for i in ids)
                print(f"{p.stem:28s} {len(ids):4d} {same / len(ids):9.0%} {sim:8.3f} {acc / len(ids):8.0%} "
                      f"{spk / len(ids):9.0%} {words:6.1f} {toks / secs if secs else 0:10.1f}")


if __name__ == "__main__":
    main()
