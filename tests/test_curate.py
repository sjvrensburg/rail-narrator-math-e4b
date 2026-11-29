"""Filtering and selection rules of scripts/curate_arxiv.py (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import curate_arxiv as ca  # noqa: E402

CC_BY = "http://creativecommons.org/licenses/by/4.0/"


def rec(**kw) -> dict:
    base = {"id": "1803.10656", "set": "stat", "datestamp": "2019-03-01", "created": "2018-03-28",
            "categories": ["stat.CO", "math.ST"], "license_url": CC_BY, "title": "t", "authors": ["a"],
            "comments": ""}
    return {**base, **kw}


def test_keeps_permissive_pre_2023():
    assert ca.keep(rec()) is None


def test_rejects_default_and_nc_licenses():
    assert ca.keep(rec(license_url="http://arxiv.org/licenses/nonexclusive-distrib/1.0/")) == "license"
    assert ca.keep(rec(license_url="http://creativecommons.org/licenses/by-nc-sa/4.0/")) == "license"


def test_rejects_post_cutoff_version_and_creation():
    assert ca.keep(rec(datestamp="2023-02-01")) == "updated"
    assert ca.keep(rec(created="2023-01-05", datestamp="2023-01-05")) == "created"


def test_rejects_withdrawn_and_cross_lists():
    assert ca.keep(rec(comments="This paper has been withdrawn by the author")) == "withdrawn"
    assert ca.keep(rec(categories=["math.PR", "stat.TH"])) == "cross-list"
    assert ca.keep(rec(set="physics", categories=["cond-mat.stat-mech"])) is None


def test_select_spreads_years_and_splits_by_document():
    cands = [rec(id=f"{y}.{i:05d}", created=f"{y}-06-01") for y in range(2010, 2020) for i in range(5)]
    chosen = ca.select(cands, {"stat": 10}, seed=1, eval_share=0.2)
    assert len(chosen) == 10
    assert len({c["created"][:4] for c in chosen}) == 10  # one per year before any year repeats
    assert sum(c["split"] == "eval" for c in chosen) == 2
    assert len({c["id"] for c in chosen}) == 10
    assert ca.select(cands, {"stat": 10}, seed=1, eval_share=0.2) == chosen  # deterministic
