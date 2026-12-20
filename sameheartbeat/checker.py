"""Check one trial's eligibility rules: which QT limits depend on an unnamed formula,
and what that means on real ECGs. Explanations are built from computed numbers only."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from .lines import rule_label, split_lines
from .registry import NAMED

API_ONE = "https://clinicaltrials.gov/api/v2/studies/{nct}?fields=NCTId,BriefTitle,EligibilityModule"
NCT_RE = re.compile(r"^NCT\d{8}$")
MAX_TEXT = 30_000   # characters; real eligibility sections are far shorter


class TrialLookupError(Exception):
    """A user-facing reason the trial could not be fetched."""


MS_NUM = re.compile(r"(?<![\d.])([3-6]\d{2})(?!\d)")


def normalise_nct(nct: str) -> str:
    nct = (nct or "").strip().upper().replace(" ", "")
    if not NCT_RE.match(nct):
        raise TrialLookupError("A ClinicalTrials.gov ID looks like NCT01234567 (NCT and 8 digits).")
    return nct


def fetch_trial(nct: str, timeout: int = 15) -> dict:
    nct = normalise_nct(nct)
    req = urllib.request.Request(API_ONE.format(nct=nct), headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            s = json.load(r)["protocolSection"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise TrialLookupError(f"{nct} was not found on ClinicalTrials.gov.") from e
        raise TrialLookupError(f"ClinicalTrials.gov answered with an error ({e.code}). Try again, "
                               "or paste the eligibility text instead.") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise TrialLookupError("ClinicalTrials.gov could not be reached. Paste the eligibility "
                               "text instead.") from e
    except (KeyError, ValueError) as e:
        raise TrialLookupError("ClinicalTrials.gov sent an unexpected answer.") from e
    return {"nct": nct, "title": s["identificationModule"].get("briefTitle", ""),
            "criteria": s.get("eligibilityModule", {}).get("eligibilityCriteria", "")}


def limits_in(line: str) -> list[int]:
    return sorted({int(x) for x in MS_NUM.findall(line)})


def flip_share(ecgs: pd.DataFrame, limit: int) -> dict:
    """On real ECGs: how often do Bazett and Fridericia disagree at this one limit?"""
    b_ok = ecgs["QTcB"] <= limit
    f_ok = ecgs["QTcF"] <= limit
    flip = b_ok != f_ok
    return {"limit": limit, "n": int(len(ecgs)),
            "bazett_excluded_pct": round(float((~b_ok).mean()) * 100, 1),
            "fridericia_excluded_pct": round(float((~f_ok).mean()) * 100, 1),
            "flip_pct": round(float(flip.mean()) * 100, 1)}


def check(criteria: str, model=None, ecgs: pd.DataFrame | None = None) -> dict:
    criteria = (criteria or "")[:MAX_TEXT]
    lines = split_lines(criteria)
    named_anywhere = sorted({m.group(0) for m in NAMED.finditer(criteria or "")})
    out = []
    texts = [ln for ln in lines]
    ml = list(model.predict(texts)) if (model is not None and texts) else [None] * len(texts)
    for ln, m in zip(texts, ml):
        r = rule_label(ln)
        item = {"text": ln, "rules": r, "ml": m,
                "agree": (m is None) or (m == r),
                "limits": limits_in(ln) if r != "other" else []}
        if ecgs is not None and r == "qtc_unnamed":
            item["real_ecg"] = [flip_share(ecgs, L) for L in item["limits"]]
        out.append(item)
    return {"lines": out, "named_anywhere": named_anywhere, "verdict": verdict(out, named_anywhere)}


def verdict(lines: list[dict], named_anywhere: list[str]) -> dict:
    limit_lines = [x for x in lines if x["rules"] != "other"]
    unnamed = [x for x in limit_lines if x["rules"] == "qtc_unnamed"]
    review = [x for x in lines if not x["agree"]]
    if not limit_lines:
        status, text = "none", "This trial sets no QTc limit in its registry eligibility text."
    elif not unnamed:
        status, text = "named", "Every QTc limit in this trial names its correction formula."
    elif named_anywhere:
        status = "partly"
        text = (f"{len(unnamed)} QTc limit line(s) name no formula, though the criteria mention "
                f"{', '.join(named_anywhere)} elsewhere. Check that every limit uses that formula.")
    else:
        status = "unnamed"
        text = (f"{len(unnamed)} QTc limit line(s) and no formula named anywhere in the criteria. "
                "Two sites using different ECG machines could reach different verdicts for the same patient.")
    if review:
        text += f" {len(review)} line(s) were read differently by the rules and the model: a person should check them."
    return {"status": status, "text": text}


def explain_flip(stat: dict) -> str:
    return (f"At a {stat['limit']} ms limit, on {stat['n']:,} real adult ECGs (PTB-XL+, not a cancer "
            f"population): Bazett excludes {stat['bazett_excluded_pct']}%, Fridericia excludes "
            f"{stat['fridericia_excluded_pct']}%, and the two disagree on {stat['flip_pct']}% of ECGs.")
