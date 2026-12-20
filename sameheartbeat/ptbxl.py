"""Measure how often QTc formula choice flips trial eligibility on real ECGs (PTB-XL+).

Data: PTB-XL+ v1.0.1 (GE Marquette 12SL features) and PTB-XL v1.0.3 metadata,
PhysioNet, CC BY 4.0. Sex: 0 = male, 1 = female. Ages over 89 are stored as 300.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import formulas as f

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

COLS_12SL = ["ecg_id", "QT_Int_Global", "RR_Mean_Global", "HR__Global",
             "QT_IntBazett_Global", "QT_IntFridericia_Global", "QT_IntFramingham_Global"]


def load(raw: Path = RAW) -> pd.DataFrame:
    feats = pd.read_csv(raw / "12sl_features.csv", usecols=COLS_12SL)
    meta = pd.read_csv(raw / "ptbxl_database.csv",
                       usecols=["ecg_id", "patient_id", "age", "sex"])
    df = feats.merge(meta, on="ecg_id", how="inner")
    df["sex"] = df["sex"].map({0: "M", 1: "F"})
    return df


def adults(df: pd.DataFrame) -> pd.DataFrame:
    """Adults with usable QT and RR. Age 300 means over 89, kept as adult."""
    d = df.dropna(subset=["QT_Int_Global", "RR_Mean_Global", "age", "sex"])
    d = d[(d["age"] >= 18) & (d["QT_Int_Global"] > 0) & (d["RR_Mean_Global"] > 0)]
    return d.copy()


def add_qtc(df: pd.DataFrame) -> pd.DataFrame:
    rr = df["RR_Mean_Global"] / 1000.0
    qt = df["QT_Int_Global"]
    hr = 60.0 / rr
    df["QTcB"] = (qt / np.sqrt(rr)).round()
    df["QTcF"] = (qt / np.cbrt(rr)).round()
    df["QTcFram"] = (qt + 154.0 * (1.0 - rr)).round()
    df["QTcH"] = (qt + 1.75 * (hr - 60.0)).round()
    df["HR"] = hr
    return df


def engine_matches_device(df: pd.DataFrame) -> dict:
    """Our vectorised maths vs the scalar engine and vs 12SL's own corrected values."""
    sample = df.sample(min(200, len(df)), random_state=0)
    scalar_ok = all(
        f.all_qtc(r.QT_Int_Global, rr_s=r.RR_Mean_Global / 1000.0)["Bazett"] == r.QTcB
        and f.all_qtc(r.QT_Int_Global, rr_s=r.RR_Mean_Global / 1000.0)["Fridericia"] == r.QTcF
        for r in sample.itertuples())
    out = {"scalar_engine_agrees_on_200_rows": bool(scalar_ok)}
    for ours, dev in [("QTcB", "QT_IntBazett_Global"), ("QTcF", "QT_IntFridericia_Global"),
                      ("QTcFram", "QT_IntFramingham_Global")]:
        m = df[dev].notna()
        diff = (df.loc[m, ours] - df.loc[m, dev]).abs()
        out[f"{ours}_vs_12SL"] = {"n": int(m.sum()), "median_abs_diff_ms": float(diff.median()),
                                  "share_within_2ms": round(float((diff <= 2).mean()), 4)}
    return out


def eligibility(df: pd.DataFrame, male_limit: float = 450, female_limit: float = 470) -> dict:
    limit = np.where(df["sex"] == "M", male_limit, female_limit)
    names = {"Bazett": "QTcB", "Fridericia": "QTcF", "Framingham": "QTcFram", "Hodges": "QTcH"}
    elig = {k: df[c] <= limit for k, c in names.items()}
    n = len(df)
    inel = {k: round(float((~v).mean()) * 100, 2) for k, v in elig.items()}
    b_vs_f = elig["Bazett"] != elig["Fridericia"]
    any_flip = pd.concat(elig.values(), axis=1).nunique(axis=1) > 1
    bands = pd.cut(df["HR"], [0, 60, 80, 100, 1000], labels=["<60", "60-80", "80-100", ">100"])
    by_band = {}
    for b in bands.cat.categories:
        m = bands == b
        by_band[b] = {"n": int(m.sum()),
                      "ineligible_bazett_pct": round(float((~elig["Bazett"][m]).mean()) * 100, 2),
                      "ineligible_fridericia_pct": round(float((~elig["Fridericia"][m]).mean()) * 100, 2),
                      "bazett_vs_fridericia_flip_pct": round(float(b_vs_f[m].mean()) * 100, 2)}
    return {
        "limits_ms": {"male": male_limit, "female": female_limit},
        "n_ecgs": n,
        "n_patients": int(df["patient_id"].nunique()),
        "ineligible_pct": inel,
        "bazett_vs_fridericia_flip_n": int(b_vs_f.sum()),
        "bazett_vs_fridericia_flip_pct": round(float(b_vs_f.mean()) * 100, 2),
        "excluded_by_bazett_only_n": int((~elig["Bazett"] & elig["Fridericia"]).sum()),
        "excluded_by_fridericia_only_n": int((elig["Bazett"] & ~elig["Fridericia"]).sum()),
        "any_formula_flip_pct": round(float(any_flip.mean()) * 100, 2),
        "by_heart_rate": by_band,
    }


def main() -> None:
    df = add_qtc(adults(load()))
    result = {
        "source": "PTB-XL+ v1.0.1 12SL features + PTB-XL v1.0.3 metadata (PhysioNet, CC BY 4.0)",
        "cohort": "adults >= 18 y with QT and RR present; one row per ECG",
        "engine_check": engine_matches_device(df),
        "borad_limits": eligibility(df, 450, 470),
        "grade3_500ms": eligibility(df, 500, 500),
    }
    out = Path(__file__).resolve().parent.parent / "data" / "ptbxl_results.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
