"""Mechanical checks on a narration, from the rules in the system prompt.

A narration is what the speech engine will say. Each check below is a rule the prompt states
("never write symbols", "do not mention the image", "leave out citation markers", ...). These
checks do not judge meaning. A passing text can still be wrong; meaning needs human review.
Thresholds are provisional until a baseline run has been read (config/train.toml [gate]).
"""

from __future__ import annotations

import re
import unicodedata

# ASCII characters the speech engine cannot voice as prose, plus markdown and quote marks.
_FORBIDDEN_CHARS = set("\\$^_{}[]|~<>=+*/%&#@`")
_QUOTES = set('"\u201c\u201d')
_MATH_BLOCKS = [(0x0370, 0x03FF), (0x1D00, 0x1DBF), (0x2200, 0x22FF), (0x2A00, 0x2AFF), (0x27C0, 0x27EF)]
_META = re.compile(r"\b(image|images|text layer|transcription|LaTeX|passage|equation number)\b", re.I)
_PREAMBLE = re.compile(r"^\s*(here is|here's|sure|certainly|the narrator|narration|answer)\b", re.I)
_CITATION = re.compile(r"\((?:[A-Z][^()]{0,60}?,\s*)?(?:19|20)\d{2}[a-z]?\)|\[\d+(?:[,–-]\s*\d+)*\]")
_WORD = re.compile(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*")
_MARKDOWN_LINE = re.compile(r"^\s*([-*+]\s|\d+\.\s|#)")
_PLAIN_TOKEN = re.compile(r"^[(\[{\"'\u201c]*[A-Za-z]{2,}(?:['\u2019-][A-Za-z]+)*[)\]}.,;:!?\"'\u201d]*$")
_MATH_ATOM = re.compile(r"[A-Za-z]|\d+(?:[.,]\d+)*|[^\sA-Za-z\d.,;:()]")


def _is_math_symbol(ch: str) -> bool:
    cp = ord(ch)
    if any(lo <= cp <= hi for lo, hi in _MATH_BLOCKS):
        return True
    return unicodedata.category(ch) == "Sm"


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def spoken_length(text_layer: str) -> int:
    """Rough number of words it takes to read the text layer aloud, notation included.

    Plain words count once. In a maths token each letter, digit run and symbol counts once:
    the text layer writes "XTt=1" for what is spoken as "the sum over t from one to T", so a
    plain word count understates formula-dense sentences badly.
    """
    n = 0
    for tok in text_layer.split():
        n += 1 if _PLAIN_TOKEN.match(tok) else len(_MATH_ATOM.findall(tok))
    return max(n, 1)


def length_limit(text_layer: str, *, display_equation: bool) -> int:
    """The prompt asks for a result "not much longer than the sentence itself", spoken.

    Calibrated on 253 teacher replies from one excluded paper (garch, 2026-11-29; recheck on the corpus): reply/spoken ratio median 1.1, max 2.0.
    """
    limit = round(1.5 * spoken_length(text_layer) + 20)
    return max(limit, 70) if display_equation else limit


def problems(narration: str, *, display_equation: bool, text_layer: str, context: str = "") -> list[str]:
    """Rules the narration breaks. Empty list means it passes every mechanical check."""
    out: list[str] = []
    text = narration.strip()
    if not text:
        return ["empty"]
    if any(c in _FORBIDDEN_CHARS for c in text):
        bad = sorted({c for c in text if c in _FORBIDDEN_CHARS})
        out.append(f"symbols: {''.join(bad)}")
    if any(_is_math_symbol(c) for c in text):
        out.append("math symbols or Greek letters")
    if any(c in _QUOTES for c in text):
        out.append("quotation marks")
    if "**" in text or any(_MARKDOWN_LINE.match(line) for line in text.splitlines()):
        out.append("markdown")
    # A meta word the document itself uses ("the captured image" in an imaging paper) is content,
    # not a mention of the request's image or text layer.
    own = (text_layer + " " + context).lower()
    meta = [m.group(0) for m in _META.finditer(text) if m.group(0).lower() not in own]
    if meta:
        out.append("mentions image, text layer or transcription")
    if _PREAMBLE.match(text):
        out.append("preamble")
    if _CITATION.search(text):
        out.append("citation or equation marker")
    # Brevity: a listener cannot skim. Limits are generous on purpose; they catch essays, not prose.
    n_out = word_count(text)
    limit = length_limit(text_layer, display_equation=display_equation)
    if n_out > limit:
        out.append(f"too long: {n_out} words (limit {limit})")
    return out
