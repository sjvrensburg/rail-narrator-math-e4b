"""The application's own verdict on an answer, plus the prompt rules the application does not check.

`rail-narrator-interpret-export check` runs rail-narrator's MathAnswerVerdict: its cleaning and its
SpokenMathsValidator (symbols, glued letters, "mostly reads notation", markdown, length). A row the
application would refuse must never become a training target, so this is the filter of record.

speech_check adds rules the prompt states that the application does not test (quotation marks,
citation markers, mention of the image, preamble). Its own length rule gives way to the
application's (operator's decision, 2026-11-29), so it is not applied here.

One long-running `check` process answers one JSON line per question; calls are serialised.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

from rnmath import speech_check

TOOL = "rail-narrator-interpret-export"
# The app's validator moves with the app (prompt math-interpret/6 changed it, rail-narrator#104), so
# the project pins its own build: $RNMATH_APP_TOOL, else artifacts/app-tool (see SOURCE.txt there),
# else the copy on PATH.
LOCAL_TOOL = Path(__file__).resolve().parents[2] / "artifacts/app-tool" / TOOL


def tool_path() -> str | None:
    return os.environ.get("RNMATH_APP_TOOL") or (str(LOCAL_TOOL) if LOCAL_TOOL.exists() else shutil.which(TOOL))


class AppChecker:
    def __init__(self, tool: str | None = None) -> None:
        exe = tool or tool_path()
        if not exe:
            raise RuntimeError(f"{TOOL} is not on PATH; it is the application's own answer check.")
        self._proc = subprocess.Popen([exe, "check", "-", "--field", "reply"], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        self._lock = threading.Lock()

    def verdict(self, reply: str, record: dict) -> dict:
        """{"accepted", "spoken", "problems"} as the application decides it."""
        line = json.dumps({"id": record["id"], "reply": reply, "text_layer": record["text_layer"],
                           "kind": record["kind"]}, ensure_ascii=False)
        with self._lock:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
            out = self._proc.stdout.readline()
        if not out:
            raise RuntimeError("the check process ended")
        res = json.loads(out)
        if "error" in res:
            raise RuntimeError(f"check could not judge {record['id']}: {res['error']}")
        return res

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)

    def __enter__(self) -> AppChecker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def prompt_rule_problems(spoken: str, record: dict) -> list[str]:
    """speech_check's rules from the prompt, without its length limit (the application's applies)."""
    return [p for p in speech_check.problems(spoken, display_equation=record["kind"] == "DisplayEquation",
                                             text_layer=record["text_layer"],
                                             context=record.get("context_before", "") + " "
                                             + record.get("context_after", ""))
            if not p.startswith("too long")]
