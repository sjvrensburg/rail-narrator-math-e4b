"""AppChecker drives the application's own validator (skipped when the export tool is absent)."""

from __future__ import annotations

import shutil

import pytest

from rnmath.app_check import TOOL, AppChecker, prompt_rule_problems, spoken_after_repair

pytestmark = pytest.mark.skipif(shutil.which(TOOL) is None, reason=f"{TOOL} not on PATH")

REC = {"id": "x", "kind": "SentenceWithMaths", "text_layer": "since zt ≡ ζt and ft ≡ 1 under H0."}
# Mostly prose: the fixed share (0.35) applies, not the passage's own (math-interpret/7).
PROSE = {"id": "p", "kind": "SentenceWithMaths",
         "text_layer": "Under the null hypothesis the two error terms coincide, so the extra component "
                       "of the model reduces to one and the test statistic follows its usual distribution."}


def test_accepts_plain_language_and_refuses_symbols_and_notation_heavy_readings():
    with AppChecker() as c:
        ok = c.verdict("Since, under the null hypothesis, the two error terms coincide and the "
                       "extra component equals one.", REC)
        assert ok["accepted"], ok
        sym = c.verdict("Since z_t equals zeta t.", REC)
        assert not sym["accepted"]
        heavy = c.verdict("Since z sub t is identically zeta sub t, and f sub t is identically 1, "
                          "under the null hypothesis.", PROSE)
        assert any("mostly reads notation" in p for p in heavy["problems"])
        # Refused for style alone: the app speaks it if the repair is not accepted.
        assert heavy["speakable"]
        assert not sym["speakable"]


def test_notation_share_follows_the_passage():
    with AppChecker() as c:
        # The same reading is accepted for a passage whose own text is mostly symbols.
        v = c.verdict("Since z sub t is identically zeta sub t, and f sub t is identically 1, "
                      "under the null hypothesis.", REC)
        assert v["accepted"], v


def test_length_allowed_takes_in_the_formulas():
    rec = {"id": "f", "kind": "DisplayEquation", "text_layer": "y = f(x)"}
    reply = " ".join(["the sum over all terms of the weight times the observed value"] * 12)
    with AppChecker() as c:
        assert any("too long" in p for p in c.verdict(reply, rec)["problems"])
        long_latex = {**rec, "formulas": ["\\sum _ { i = 1 } ^ { n } w _ { i } y _ { i } " * 12]}
        assert c.verdict(reply, long_latex)["accepted"]


def test_spoken_after_repair_mirrors_the_app():
    ok, soft, hard = ({"app_problems": [], "speakable": True},
                      {"app_problems": ["It mostly reads notation"], "speakable": True},
                      {"app_problems": ["It writes notation as symbols"], "speakable": False})
    assert spoken_after_repair([ok]) == 0
    assert spoken_after_repair([soft, ok]) == 1      # an accepted repair is preferred
    assert spoken_after_repair([soft, hard]) == 0    # else the first answer refused for style alone
    assert spoken_after_repair([hard, soft]) == 1    # whichever turn gave it
    assert spoken_after_repair([hard, hard]) is None  # rule reading
    assert spoken_after_repair([{"app_problems": ["cut off (length)"]}]) is None


def test_app_strips_wrapping_quotes_and_prompt_rules_skip_length():
    with AppChecker() as c:
        v = c.verdict('"The variance grows over time."', REC)
        assert v["spoken"] == "The variance grows over time."
    long_reply = " ".join(["word"] * 200)
    assert prompt_rule_problems(long_reply, REC) == []
    assert prompt_rule_problems("As shown in the image, it grows.", REC)
