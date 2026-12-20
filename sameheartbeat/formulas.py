"""Formulas that trial eligibility rules depend on, often without naming one.

QTc: the QT interval corrected for heart rate.
Kidney function: creatinine clearance (Cockcroft-Gault) or eGFR (CKD-EPI 2021).

All inputs are plain numbers; nothing here reads data or guesses units.
"""

from __future__ import annotations

import math

QTC_FORMULAS = ("Bazett", "Fridericia", "Framingham", "Hodges")

MICROMOL_PER_MG_DL_CREATININE = 88.4


def rr_seconds(heart_rate_bpm: float) -> float:
    """RR interval in seconds from heart rate in beats per minute."""
    if heart_rate_bpm <= 0:
        raise ValueError("heart rate must be positive")
    return 60.0 / heart_rate_bpm


def qtc(qt_ms: float, heart_rate_bpm: float | None = None, formula: str = "Fridericia",
        rr_s: float | None = None) -> float:
    """Corrected QT in milliseconds.

    Give either heart_rate_bpm or rr_s (RR interval in seconds).
    Bazett:     QT / RR^(1/2)
    Fridericia: QT / RR^(1/3)
    Framingham: QT + 154 * (1 - RR)
    Hodges:     QT + 1.75 * (HR - 60)
    """
    if qt_ms <= 0:
        raise ValueError("QT must be positive")
    if rr_s is None:
        if heart_rate_bpm is None:
            raise ValueError("give heart_rate_bpm or rr_s")
        rr_s = rr_seconds(heart_rate_bpm)
    elif rr_s <= 0:
        raise ValueError("RR must be positive")
    hr = 60.0 / rr_s

    if formula == "Bazett":
        return qt_ms / math.sqrt(rr_s)
    if formula == "Fridericia":
        return qt_ms / rr_s ** (1.0 / 3.0)
    if formula == "Framingham":
        return qt_ms + 154.0 * (1.0 - rr_s)
    if formula == "Hodges":
        return qt_ms + 1.75 * (hr - 60.0)
    raise ValueError(f"unknown QTc formula: {formula}")


def all_qtc(qt_ms: float, heart_rate_bpm: float | None = None,
            rr_s: float | None = None) -> dict[str, float]:
    """QTc by every formula, rounded to whole milliseconds."""
    return {f: round(qtc(qt_ms, heart_rate_bpm, f, rr_s)) for f in QTC_FORMULAS}


def qtc_eligible(qtc_ms: float, limit_ms: float) -> bool:
    """Eligible when QTc is at or below the limit (over the limit fails)."""
    return qtc_ms <= limit_ms


def qtc_limit(sex: str, male_limit: float = 450.0, female_limit: float = 470.0) -> float:
    """Sex-specific limit, defaults as used by Borad et al. 2013."""
    s = sex.strip().lower()
    if s in ("m", "male"):
        return male_limit
    if s in ("f", "female"):
        return female_limit
    raise ValueError(f"unknown sex: {sex}")


def creatinine_mg_dl(value: float, unit: str) -> float:
    """Serum creatinine in mg/dL from mg/dL or umol/L."""
    u = unit.strip().lower().replace("µ", "u")
    if u in ("mg/dl",):
        return value
    if u in ("umol/l",):
        return value / MICROMOL_PER_MG_DL_CREATININE
    raise ValueError(f"unknown creatinine unit: {unit}")


def cockcroft_gault(age_y: float, weight_kg: float, scr_mg_dl: float, sex: str) -> float:
    """Creatinine clearance (mL/min): (140 - age) * weight / (72 * SCr), x0.85 if female."""
    if scr_mg_dl <= 0 or weight_kg <= 0:
        raise ValueError("creatinine and weight must be positive")
    crcl = (140.0 - age_y) * weight_kg / (72.0 * scr_mg_dl)
    if sex.strip().lower() in ("f", "female"):
        crcl *= 0.85
    return crcl


def ckd_epi_2021(age_y: float, scr_mg_dl: float, sex: str) -> float:
    """eGFR (mL/min/1.73 m2), race-free CKD-EPI 2021 creatinine equation."""
    if scr_mg_dl <= 0:
        raise ValueError("creatinine must be positive")
    female = sex.strip().lower() in ("f", "female")
    kappa = 0.7 if female else 0.9
    alpha = -0.241 if female else -0.302
    ratio = scr_mg_dl / kappa
    egfr = (142.0 * min(ratio, 1.0) ** alpha * max(ratio, 1.0) ** -1.200
            * 0.9938 ** age_y)
    if female:
        egfr *= 1.012
    return egfr


def flips(results: dict[str, float], limit: float) -> bool:
    """True when the formulas disagree about eligibility for this one person."""
    verdicts = {qtc_eligible(v, limit) for v in results.values()}
    return len(verdicts) > 1
