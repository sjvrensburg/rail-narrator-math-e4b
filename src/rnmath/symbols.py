"""Which of a passage's symbols a spoken answer names, so a repair that drops them can be refused.

The app's "mostly reads notation" rule refuses answers whose words are mostly notation. In
sentences that define or list symbols ("d sub alpha, d sub beta and d sub gamma are the lengths of
the bisectors") the notation is the content, and a repair can pass the rule only by dropping the
names ("the three lengths are those of the bisectors"). A listener then cannot follow later uses of
d sub beta. Such repairs must not become training targets (operator's decision, 2026-11-30).

A spoken symbol is a single letter or a Greek letter name, optionally with "sub"/"hat"/"bar"/
"tilde"/"star"/"prime" parts ("d sub alpha", "mu alpha", "x hat", "theta"). Mentions are
normalised (lower case, "sub" dropped), so "O sub alpha" and "O alpha" are the same symbol.
Only symbols grounded in the passage count: the base letter must occur in the text layer or the
formula LaTeX, so a repair may drop a symbol the first answer invented.
"""

from __future__ import annotations

import re

GREEK = ["alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega"]
GREEK_CHARS = dict(zip(
    ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega"],
    "αβγδεζηθικλμνξοπρστυφχψω", strict=True))
MODIFIERS = {"hat", "bar", "tilde", "star", "prime", "check", "dot"}
# Single letters that are also ordinary English words; not counted as symbols when alone.
COMMON = {"a", "i"}

# Apostrophes stay inside words, so "triangle's" is not read as the symbol s.
_word = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


def _base_ok(base: str) -> bool:
    return base in GREEK or (len(base) == 1 and base.isalpha())


def spoken_symbols(text: str) -> set[str]:
    """Normalised symbol mentions in a spoken answer, e.g. {"d alpha", "mu", "x hat"}."""
    words = _word.findall(text)
    out, i = set(), 0
    while i < len(words):
        w = words[i].lower()
        if not _base_ok(w):
            i += 1
            continue
        parts, j = [w], i + 1
        while j < len(words):
            nxt = words[j].lower()
            if nxt == "sub" and j + 1 < len(words) and (_base_ok(words[j + 1].lower())
                                                       or words[j + 1].isdigit()):
                parts.append(words[j + 1].lower())
                j += 2
            elif nxt in MODIFIERS:
                parts.append(nxt)
                j += 1
            elif len(parts) == 1 and (nxt.isdigit() or (nxt in GREEK and w not in GREEK)):
                # "O alpha", "x 2": an index read without "sub". Two Greek names in a row are a
                # product ("beta gamma"), so they stay two symbols.
                parts.append(nxt)
                j += 1
            else:
                break
        if len(parts) > 1 or w in GREEK or (len(w) == 1 and w not in COMMON):
            out.add(" ".join(parts))
        i = j
    return out


def _grounded(symbol: str, passage: str) -> bool:
    base = symbol.split()[0]
    if base in GREEK:
        name = base.replace("var", "")
        return f"\\{base}" in passage or f"\\{name}" in passage or GREEK_CHARS.get(name, "\0") in passage
    return re.search(rf"(?<![A-Za-z]){re.escape(base)}(?![a-z])", passage, re.IGNORECASE) is not None


def dropped_symbols(first: str, repaired: str, passage: str) -> list[str]:
    """Symbols the first answer named, that the passage has, and that the repair no longer names.

    From math-interpret/8 an index that only counts along something is left out ("x sub t" is
    said "x"), so a symbol still counts as named when the repair says its bare base letter."""
    first_s = {s for s in spoken_symbols(first) if _grounded(s, passage)}
    kept = spoken_symbols(repaired)
    kept_bases = {k.split()[0] for k in kept}
    return sorted(s for s in first_s - kept if s.split()[0] not in kept_bases)


def symbol_loss_problem(first: str, repaired: str, passage: str, min_kept: float = 0.5) -> str | None:
    """A problem string if the repair keeps fewer than `min_kept` of the passage's named symbols."""
    first_s = {s for s in spoken_symbols(first) if _grounded(s, passage)}
    if len(first_s) < 2:
        return None
    lost = dropped_symbols(first, repaired, passage)
    if len(first_s) - len(lost) < min_kept * len(first_s):
        return f"drops the passage's symbols ({len(lost)} of {len(first_s)}: {', '.join(lost[:4])})"
    return None


def passage_text(record: dict) -> str:
    """The text a symbol must occur in to count: the text layer and the formula model's LaTeX."""
    formulas = [f.get("latex", "") if isinstance(f, dict) else (f or "") for f in record.get("formulas") or []]
    return record.get("text_layer", "") + " " + " ".join(formulas)
