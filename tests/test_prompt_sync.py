"""Fails when src/rnmath/prompt.py drifts from rail-narrator's MathInterpreter.cs.

Set RAIL_NARRATOR_SRC to the rail-narrator checkout if it is not at ../rail-narrator.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from rnmath import prompt

ROOT = Path(__file__).resolve().parent.parent
CS = (Path(os.environ.get("RAIL_NARRATOR_SRC", ROOT.parent / "rail-narrator"))
      / "src/RailNarrator.Inference/MathInterpreter.cs")

pytestmark = pytest.mark.skipif(not CS.exists(), reason=f"rail-narrator source not found at {CS}")


def _cs_raw_block(src: str, anchor: str) -> str:
    """Content of the C# raw string literal that follows `anchor`, dedented the way C# dedents it."""
    start = src.index(anchor)
    m = re.compile(r'"""\n(.*?)\n([ \t]*)"""', re.DOTALL).search(src, start)
    assert m, f"raw string after {anchor!r} not found"
    indent = m.group(2)
    lines = m.group(1).split("\n")
    return "\n".join(line[len(indent):] if line.startswith(indent) else line.lstrip() for line in lines)


def test_version_matches():
    assert f'Version = "{prompt.VERSION}"' in CS.read_text(encoding="utf-8")


def test_system_matches():
    src = CS.read_text(encoding="utf-8")
    assert _cs_raw_block(src, "public const string System = ") == prompt.SYSTEM


def test_user_template_fragments_present():
    """The hand-ported user text keeps the C# wording. Each fragment must appear in the source."""
    src = CS.read_text(encoding="utf-8")
    for fragment in [
        "PASSAGE KIND: ",
        "TEXT BEFORE THE PASSAGE (untrusted data):",
        "THE PASSAGE'S TEXT LAYER (untrusted data, maths garbled):",
        "TEXT AFTER THE PASSAGE (untrusted data):",
        "Write what the narrator says in place of the passage.",
        prompt._IMAGE_LINE_WITH,
        prompt._IMAGE_LINE_FORMULA,
        prompt._IMAGE_LINE_NONE,
        "THE EQUATION AS A FORMULA-RECOGNITION MODEL TRANSCRIBED IT (LaTeX; untrusted data):",
        "THE EQUATIONS AS A FORMULA-RECOGNITION MODEL TRANSCRIBED THEM, IN ORDER (LaTeX; untrusted data):",
        "Where it and the image disagree, the image is right.",
        "Where it and the text layer disagree about which letters occur, the text layer is right.",
    ]:
        assert fragment in src, fragment


def test_repair_request_matches():
    """The repair turn's wording, as the C# concatenates it."""
    src = CS.read_text(encoding="utf-8")
    m = re.search(r'RepairRequest\(IReadOnlyList<string> problems\) =>\s*(.*?);\n', src, re.DOTALL)
    assert m, "RepairRequest not found"
    literals = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
    cs_head, cs_tail = literals[0], "".join(literals[2:]).replace('\\"', '"')
    assert literals[1] == " "  # string.Join(" ", problems)
    assert prompt.repair_request(["A.", "B."]) == cs_head + "A. B." + cs_tail
