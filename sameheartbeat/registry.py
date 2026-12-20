"""Audit ClinicalTrials.gov: how often do cancer trials set a QTc limit without naming the formula?

Pulls eligibility text through the public ClinicalTrials.gov API v2, finds QTc cutoffs,
and classifies each trial's QTc rule as formula named / not named, by fixed rules.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://clinicaltrials.gov/api/v2/studies"
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "registry_raw.jsonl"

FIELDS = "NCTId,BriefTitle,EligibilityModule,StartDate,LeadSponsor,Phase,OverallStatus"
# Plain term search misses most trials (441 hits for "QTc" in cancer on 2026-12-20);
# searching the eligibility field directly finds ~10,000. Always search that field.
QUERY = 'AREA[EligibilityCriteria](QTc OR QTcF OR QTcB OR "QT interval" OR "corrected QT")'

# A QT/QTc mention followed (within a short window) by a limit. Hand-checking 166
# held-out lines showed limits written as "470 msecs", "0.47 seconds", "QTc > 450 for
# men" (no unit) and plain "QT interval >= 450 ms" (sex-specific QTc-style limits).
QT_WORD = r"\bqt"
LIMIT = (r"(?:\b\d{3}\s*(?:ms\b|msecs?\b|milli\s*sec\w*)"            # 470 ms / msecs / milliseconds
         r"|\b0?\.\d{2,3}\s*(?:s\b|secs?\b|seconds?\b)"               # 0.47 seconds
         r"|[><≥≤]\s*(?:/?=\s*)?[3-6]\d{2}\b(?!\s*(?:mg|mm|u/l|bpm|ml|%|x|×)))")  # > 450 (no unit)
CUTOFF = re.compile(QT_WORD + r"[^.\n;]{0,120}?" + LIMIT, re.I)
# An explicitly uncorrected QT limit needs no formula.
UNCORRECTED = re.compile(r"\b(?:absolute|uncorrected|raw)\s+qt\b|\bqt\s*\(uncorrected", re.I)


def has_qtc_limit(line: str) -> bool:
    return bool(CUTOFF.search(line)) and not UNCORRECTED.search(line)
# Formula names as registries actually spell them: Fredericia, Frediricia, Friderica,
# Friedericia, Frederichs, Bazzett, Bazet, QTc(F) ... (seen in the 2026-12-20 pull).
NAMED = re.compile(
    r"\bfri?e?d\w*ric\w*(?<!frederick)\b|\bbaz+et+\w*|framingham|hodges?\b|"
    r"\bqtc\s*[fb]\b|\bqtc\s*\(\s*[fb]\s*\)|\bqt\s*c\s*f\b", re.I)


def fetch(max_pages: int = 200, sleep_s: float = 0.4) -> int:
    """Download all matching cancer studies to data/registry_raw.jsonl. Returns count."""
    DATA.mkdir(exist_ok=True)
    token, n = None, 0
    with RAW.open("w") as out:
        for _ in range(max_pages):
            q = {"query.cond": "cancer OR neoplasm OR tumor OR lymphoma OR leukemia OR myeloma",
                 "query.term": QUERY, "fields": FIELDS, "pageSize": 1000, "format": "json"}
            if token:
                q["pageToken"] = token
            url = API + "?" + urllib.parse.urlencode(q)
            with urllib.request.urlopen(url, timeout=120) as r:
                page = json.load(r)
            for s in page.get("studies", []):
                out.write(json.dumps(s) + "\n")
                n += 1
            token = page.get("nextPageToken")
            if not token:
                break
            time.sleep(sleep_s)
    return n


def qtc_sentences(text: str) -> list[str]:
    """Lines of the eligibility text that set a QTc cutoff in ms."""
    lines = re.split(r"\n+|(?<=[.;])\s+", text or "")
    return [ln.strip() for ln in lines if has_qtc_limit(ln)]


def classify(text: str) -> dict:
    """Formula named anywhere in the eligibility text counts as named.

    named:      a formula is named (Fridericia, Bazett, QTcF, ...)
    not_named:  a QTc cutoff is set and no formula is named anywhere in the criteria
    no_cutoff:  no QTc cutoff in ms found
    """
    sents = qtc_sentences(text)
    if not sents:
        return {"label": "no_cutoff", "evidence": [], "formulas": []}
    found = sorted({m.group(0).lower() for m in NAMED.finditer(text or "")})
    return {"label": "named" if found else "not_named", "evidence": sents[:3], "formulas": found}


def rows() -> list[dict]:
    out = []
    for line in RAW.read_text().splitlines():
        s = json.loads(line)["protocolSection"]
        text = s.get("eligibilityModule", {}).get("eligibilityCriteria", "")
        c = classify(text)
        out.append({
            "nct": s["identificationModule"]["nctId"],
            "title": s["identificationModule"].get("briefTitle", ""),
            "start": s.get("statusModule", {}).get("startDateStruct", {}).get("date", ""),
            "status": s.get("statusModule", {}).get("overallStatus", ""),
            "sponsor": s.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", ""),
            "sponsor_class": s.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class", ""),
            "phases": s.get("designModule", {}).get("phases", []),
            **c,
        })
    return out


def summary(rs: list[dict]) -> dict:
    with_cut = [r for r in rs if r["label"] != "no_cutoff"]
    nn = [r for r in with_cut if r["label"] == "not_named"]

    def share(sub):
        w = [r for r in sub if r["label"] != "no_cutoff"]
        return {"n_with_cutoff": len(w),
                "not_named_pct": round(100 * sum(r["label"] == "not_named" for r in w) / len(w), 1) if w else None}

    by_year = {}
    for y0, y1 in [(2000, 2009), (2010, 2014), (2015, 2019), (2020, 2022), (2023, 2026)]:
        by_year[f"{y0}-{y1}"] = share([r for r in rs if r["start"][:4].isdigit() and y0 <= int(r["start"][:4]) <= y1])
    by_class = {c: share([r for r in rs if r["sponsor_class"] == c]) for c in ("INDUSTRY", "OTHER", "NIH", "OTHER_GOV")}
    return {"n_trials_pulled": len(rs), "n_with_qtc_cutoff": len(with_cut),
            "n_not_named": len(nn),
            "not_named_pct": round(100 * len(nn) / len(with_cut), 1) if with_cut else None,
            "by_start_year": by_year, "by_sponsor_class": by_class}


if __name__ == "__main__":
    import sys
    if "--fetch" in sys.argv:
        print("fetched", fetch())
    rs = rows()
    (DATA / "registry_rows.json").write_text(json.dumps(rs, indent=1))
    s = summary(rs)
    (DATA / "registry_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
