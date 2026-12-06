"""Native-speaker corrections (decision L28).

During grading, the native speakers marked some of Qwen's translations wrong or partly
right and wrote the correct meaning. `data/corrections/corrections.csv` holds those fixes;
the service shows them instead of the AI's answer, labelled as corrected, with the AI's
original kept alongside (`ai_translation`). One row per fix:

    lang, text (the line exactly as spoken), phrase (empty = the whole line's translation;
    a flagged phrase = that phrase's chip), correction, note, clip, line

The evaluation measures the AI before correction: scripts/score.py and scripts/baseline.py
set CORRECTIONS=off.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class LineFix:
    translation: str | None = None
    note: str = ""
    phrases: dict[str, tuple[str, str]] = field(default_factory=dict)  # phrase -> (chip, note)


class Corrections:
    def __init__(self, path: Path | None):
        self.by_line: dict[tuple[str, str], LineFix] = {}
        if path is None or not path.exists():
            return
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                lang, text = (row.get("lang") or "").strip(), norm(row.get("text") or "")
                fix_text = (row.get("correction") or "").strip()
                if not lang or not text or not fix_text:
                    continue
                fix = self.by_line.setdefault((lang, text), LineFix())
                phrase, note = (row.get("phrase") or "").strip(), (row.get("note") or "").strip()
                if phrase:
                    fix.phrases[phrase] = (fix_text, note)
                else:
                    fix.translation, fix.note = fix_text, note

    def get(self, lang: str, line: str) -> LineFix | None:
        return self.by_line.get((lang, norm(line)))

    def __len__(self) -> int:
        return len(self.by_line)
