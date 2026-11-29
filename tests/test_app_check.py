"""AppChecker drives the application's own validator (skipped when the export tool is absent)."""

from __future__ import annotations

import shutil

import pytest

from rnmath.app_check import TOOL, AppChecker, prompt_rule_problems

pytestmark = pytest.mark.skipif(shutil.which(TOOL) is None, reason=f"{TOOL} not on PATH")

REC = {"id": "x", "kind": "SentenceWithMaths", "text_layer": "since zt ≡ ζt and ft ≡ 1 under H0."}


def test_accepts_plain_language_and_refuses_symbols_and_notation_heavy_readings():
    with AppChecker() as c:
        ok = c.verdict("Since, under the null hypothesis, the two error terms coincide and the "
                       "extra component equals one.", REC)
        assert ok["accepted"], ok
        sym = c.verdict("Since z_t equals zeta t.", REC)
        assert not sym["accepted"]
        heavy = c.verdict("Since z sub t is identically zeta sub t, and f sub t is identically 1, "
                          "under the null hypothesis.", REC)
        assert any("mostly reads notation" in p for p in heavy["problems"])


def test_app_strips_wrapping_quotes_and_prompt_rules_skip_length():
    with AppChecker() as c:
        v = c.verdict('"The variance grows over time."', REC)
        assert v["spoken"] == "The variance grows over time."
    long_reply = " ".join(["word"] * 200)
    assert prompt_rule_problems(long_reply, REC) == []
    assert prompt_rule_problems("As shown in the image, it grows.", REC)
