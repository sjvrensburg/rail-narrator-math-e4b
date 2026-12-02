"""Calibration text for an importance matrix: training conversations as the chat template renders them.

Text only (no images): the system prompt, the user text, the target, for a seeded random sample of the
rows of the final training set. The importance matrix then weights the tensors that matter for this task
when the model is quantised to Q4_K_M (plan step 6.1).

    .venv/bin/python scripts/make_calib.py data/out/targets-round5.jsonl artifacts/quant/calib-r5.txt [N]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from rnmath import prompt  # noqa: E402


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1300
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = random.Random(7).sample(rows, min(n, len(rows)))
    tok = AutoTokenizer.from_pretrained(ROOT / "artifacts/base/gemma-4-E4B-it")
    texts = []
    for r in rows:
        msgs = [{"role": "system", "content": prompt.SYSTEM},
                {"role": "user", "content": prompt.build_user_text_from_record(r)}]
        if r.get("repair_turn"):
            msgs += [{"role": "assistant", "content": r["first_reply"]},
                     {"role": "user", "content": prompt.repair_request(r["first_problems"])}]
        msgs.append({"role": "assistant", "content": r["target"]})
        texts.append(tok.apply_chat_template(msgs, tokenize=False))
    out.write_text("\n".join(texts), encoding="utf-8")
    print(f"{len(texts)} conversations, {out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
