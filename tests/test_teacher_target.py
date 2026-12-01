"""teacher._target: the training target is what the app speaks (math-interpret/7), within our rules."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import teacher  # noqa: E402

REC = {"text_layer": "dα, dβ and dγ are the lengths of the bisectors of the external angles"}
NAMES = "d sub alpha, d sub beta, and d sub gamma are the lengths of the bisectors."
SOFT = ["It mostly reads notation (9 of 14 words) instead of saying what it means."]


def att(spoken, app=(), rules=(), speakable=True, **kw):
    return {"spoken": spoken, "app_problems": list(app), "rule_problems": list(rules),
            "speakable": speakable, **kw}


def test_accepted_first_answer():
    assert teacher._target([att(NAMES)], REC) == (0, [])


def test_first_answer_kept_for_style_when_the_repair_fails():
    attempts = [att(NAMES, SOFT), att("d_alpha.", ["It writes notation as symbols"], speakable=False)]
    assert teacher._target(attempts, REC) == (0, [])


def test_accepted_repair_preferred_but_not_if_it_drops_the_symbols():
    keeps = [att(NAMES, SOFT), att("The bisectors have lengths d alpha, d beta and d gamma.")]
    assert teacher._target(keeps, REC) == (1, [])
    drops = [att(NAMES, SOFT), att("The three lengths are those of the bisectors.")]
    k, problems = teacher._target(drops, REC)
    assert k == 1 and problems and "drops the passage's symbols" in drops[1]["rule_problems"][0]


def test_rule_reading_and_prompt_rules_drop_the_row():
    hard = att("d_alpha.", ["It writes notation as symbols"], speakable=False)
    assert teacher._target([hard, hard], REC)[0] is None
    k, problems = teacher._target([att(NAMES, SOFT, ["mentions the image"]), hard], REC)
    assert k == 0 and problems == ["mentions the image"]


def test_student_answer_is_never_the_target():
    student = att(NAMES, SOFT, source="student:r2")
    hard = att("d_alpha.", ["It writes notation as symbols"], speakable=False)
    k, problems = teacher._target([student, hard], REC)
    assert k is None and problems
