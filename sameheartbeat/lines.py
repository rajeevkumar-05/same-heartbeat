"""Turn registry eligibility text into one row per QT-related line, with rule labels.

Labels (per line):
  qtc_named    sets a corrected-QT limit in ms and names the formula in that line
  qtc_unnamed  sets a corrected-QT limit in ms and names no formula in that line
  other        mentions QT but sets no corrected-QT limit (history, drugs, uncorrected QT ...)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .registry import NAMED, RAW, has_qtc_limit

DATA = Path(__file__).resolve().parent.parent / "data"
QT_ANY = re.compile(r"\bqt", re.I)


def rule_label(line: str) -> str:
    if not has_qtc_limit(line):
        return "other"
    return "qtc_named" if NAMED.search(line) else "qtc_unnamed"


def split_lines(text: str) -> list[str]:
    parts = re.split(r"\n+", text or "")
    return [re.sub(r"\s+", " ", p).strip(" *-•\t") for p in parts if QT_ANY.search(p)]


def build(test_trials: int = 120, seed: int = 7) -> dict:
    rows = []
    for line in RAW.read_text().splitlines():
        s = json.loads(line)["protocolSection"]
        nct = s["identificationModule"]["nctId"]
        text = s.get("eligibilityModule", {}).get("eligibilityCriteria", "")
        for ln in split_lines(text):
            if 8 <= len(ln) <= 600:
                rows.append({"nct": nct, "text": ln, "rule": rule_label(ln)})
    ncts = sorted({r["nct"] for r in rows})
    random.Random(seed).shuffle(ncts)
    dev = set(ncts[:test_trials])                 # hand-labelled first; rules were tuned on it
    test = set(ncts[test_trials:2 * test_trials])  # fresh, never looked at while tuning
    for r in rows:
        r["split"] = "dev" if r["nct"] in dev else "test" if r["nct"] in test else "train"
    (DATA / "qt_lines.json").write_text(json.dumps(rows))
    return {"lines": len(rows), "trials": len(ncts),
            "dev_lines": sum(r["split"] == "dev" for r in rows),
            "test_lines": sum(r["split"] == "test" for r in rows)}


if __name__ == "__main__":
    print(build())
