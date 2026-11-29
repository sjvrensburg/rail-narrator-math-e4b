"""A teacher run stopped by an exhausted balance continues where it stopped (no network)."""

from __future__ import annotations

import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import teacher  # noqa: E402

from rnmath.app_check import TOOL  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which(TOOL) is None, reason=f"{TOOL} not on PATH")

REPLY = "The variance grows over time, and the estimate settles down as the sample gets larger."


def _export(tmp: Path, n: int) -> Path:
    doc = tmp / "export" / "doc1"
    (doc / "img").mkdir(parents=True)
    (doc / "manifest.json").write_text("{}")
    rows = []
    for i in range(n):
        (doc / "img" / f"p{i}.png").write_bytes(b"\x89PNG fake")
        rows.append({"id": f"p{i}", "split": "train", "kind": "SentenceWithMaths", "text_layer": "the variance grows",
                     "context_before": "", "context_after": "", "images": [f"img/p{i}.png"], "formulas": []})
    (doc / "passages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp / "export"


def _args(root: Path, out_dir: Path) -> Namespace:
    return Namespace(root=root, out_dir=out_dir, split="train", allow_split=False, dry_run=False,
                     thinking="off", max_tokens=None, workers=1, limit=None, guidance=None)


def test_stops_on_402_and_resumes(tmp_path, monkeypatch):
    root, out_dir = _export(tmp_path, 6), tmp_path / "teacher"
    monkeypatch.setenv(teacher.KEY_ENV, "test-not-a-key")
    monkeypatch.setattr(teacher, "_balance", lambda key: "test")
    calls = {"n": 0}

    def fake_call(messages, api_key, thinking="off", max_tokens=None):
        calls["n"] += 1
        if calls["n"] > 3:
            raise teacher.Fatal("HTTP 402 (insufficient balance): test")
        return {"content": REPLY, "reasoning": "", "finish_reason": "stop", "model": "m",
                "usage": {"prompt_cache_miss_tokens": 10, "completion_tokens": 5}, "seconds": 0.1}

    monkeypatch.setattr(teacher, "_call", fake_call)
    with pytest.raises(SystemExit) as stopped:
        teacher.cmd_generate_corpus(_args(root, out_dir))
    assert stopped.value.code == 3
    rows = (out_dir / "doc1.jsonl").read_text().splitlines()
    assert len(rows) == 3 and len((out_dir / "doc1.log.jsonl").read_text().splitlines()) == 3

    calls["n"] = -100  # credit topped up
    with pytest.raises(SystemExit) as resumed:
        teacher.cmd_generate_corpus(_args(root, out_dir))
    assert resumed.value.code == 0
    rows = [json.loads(r) for r in (out_dir / "doc1.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == [f"p{i}" for i in range(6)]  # each exactly once
    assert calls["n"] == -97  # only the three missing passages were sent

    merged = tmp_path / "targets-train.jsonl"
    teacher.cmd_merge(Namespace(out=merged, out_dir=out_dir, split="train"))
    first = json.loads(merged.read_text().splitlines()[0])
    assert (merged.parent / first["images"][0]).resolve() == (root / "doc1/img/p0.png").resolve()


def test_refuses_eval_split(tmp_path):
    with pytest.raises(SystemExit, match="refusing split"):
        teacher.cmd_generate_corpus(Namespace(**{**vars(_args(tmp_path, tmp_path)), "split": "eval"}))
