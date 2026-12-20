"""Validate and check a screening log: formula-sensitive QTc verdicts and creatinine unit errors."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ("id", "sex", "qt_ms", "heart_rate")
MAX_ROWS = 5000
QT_RANGE = (200, 800)      # ms, physiologically plausible window for a measured QT
HR_RANGE = (20, 250)       # bpm


class LogError(ValueError):
    """A problem with the uploaded log that the user can fix."""


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return the usable rows and a list of plain-language notes about rows set aside."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise LogError(f"Missing column(s): {', '.join(missing)}. Needed: {', '.join(REQUIRED)}.")
    if len(df) == 0:
        raise LogError("The file has no rows.")
    if len(df) > MAX_ROWS:
        raise LogError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    notes = []
    df = df.copy()
    df["sex"] = df["sex"].astype(str).str.strip().str.upper().str[0].map({"M": "M", "F": "F"})
    for c in ("qt_ms", "heart_rate", "creatinine", "age", "weight_kg"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_sex = df["sex"].isna()
    bad_num = df["qt_ms"].isna() | df["heart_rate"].isna()
    bad_qt = ~df["qt_ms"].between(*QT_RANGE)
    bad_hr = ~df["heart_rate"].between(*HR_RANGE)
    for mask, why in [(bad_sex, "sex is not M or F"), (bad_num & ~bad_sex, "QT or heart rate is not a number"),
                      (bad_qt & ~bad_num, f"QT outside {QT_RANGE[0]}-{QT_RANGE[1]} ms"),
                      (bad_hr & ~bad_num, f"heart rate outside {HR_RANGE[0]}-{HR_RANGE[1]} bpm")]:
        if mask.any():
            notes.append(f"{int(mask.sum())} row(s) set aside: {why}.")
    ok = ~(bad_sex | bad_num | bad_qt | bad_hr)
    if not ok.any():
        raise LogError("No usable rows. " + " ".join(notes))
    return df[ok].reset_index(drop=True), notes


def assess(df: pd.DataFrame, limit_m: float, limit_f: float) -> pd.DataFrame:
    out = df.copy()
    rr = 60.0 / out["heart_rate"]
    lim = np.where(out["sex"] == "M", limit_m, limit_f)
    out["QTc Bazett"] = (out["qt_ms"] / np.sqrt(rr)).round().astype(int)
    out["QTc Fridericia"] = (out["qt_ms"] / np.cbrt(rr)).round().astype(int)
    out["Bazett"] = np.where(out["QTc Bazett"] <= lim, "eligible", "excluded")
    out["Fridericia"] = np.where(out["QTc Fridericia"] <= lim, "eligible", "excluded")
    out["Formula-sensitive"] = np.where(out["Bazett"] != out["Fridericia"], "yes", "")
    if "creatinine" in out:
        unit = out.get("creatinine_unit", pd.Series("mg/dL", index=out.index)).astype(str).str.lower()
        unit = unit.str.replace("µ", "u", regex=False)
        mg = unit.str.startswith("mg")
        umol = unit.str.contains("mol")
        # Serum creatinine is ~0.3-15 mg/dL (~25-1300 umol/L); a value on the wrong side
        # of 15 for its stated unit was almost certainly entered in the other unit.
        implausible = (mg & (out["creatinine"] > 15)) | (umol & (out["creatinine"] < 15))
        out["Unit check"] = np.where(implausible, "implausible for its unit", "")
    return out


def sample_log(ecgs: pd.DataFrame, n: int = 40, seed: int = 11) -> pd.DataFrame:
    """Real PTB-XL QT and heart rate; creatinine, weight and two unit errors are invented."""
    rng = np.random.default_rng(3)
    s = ecgs.sample(n, random_state=seed).reset_index(drop=True)
    log = pd.DataFrame({"id": [f"S-{i + 1:02d}" for i in range(n)], "sex": s["sex"], "qt_ms": s["QT"],
                        "heart_rate": s["HR"].round(), "age": s["age"].astype(int),
                        "weight_kg": rng.integers(55, 95, n),
                        "creatinine": rng.normal(0.95, 0.2, n).round(2), "creatinine_unit": "mg/dL"})
    log.loc[[4, 17], "creatinine"] = [84.0, 97.0]
    return log
