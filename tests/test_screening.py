import pandas as pd
import pytest

from sameheartbeat.screening import LogError, assess, validate


def log(**over):
    base = {"id": ["a", "b"], "sex": ["M", "f"], "qt_ms": [360, 480], "heart_rate": [95, 50]}
    base.update(over)
    return pd.DataFrame(base)


def test_valid_log_passes_and_normalises_sex():
    df, notes = validate(log())
    assert list(df.sex) == ["M", "F"] and notes == []


def test_missing_column_is_explained():
    with pytest.raises(LogError, match="heart_rate"):
        validate(pd.DataFrame({"id": [1], "sex": ["M"], "qt_ms": [400]}))


def test_bad_rows_are_set_aside_with_reasons():
    df, notes = validate(log(qt_ms=[360, 9999], sex=["M", "X"]))
    assert len(df) == 1
    assert any("sex" in n for n in notes)


def test_non_numeric_values():
    df, notes = validate(log(heart_rate=["95", "fast"]))
    assert len(df) == 1 and any("not a number" in n for n in notes)


def test_all_bad_raises():
    with pytest.raises(LogError):
        validate(log(sex=["?", "?"]))


def test_column_names_are_case_insensitive():
    df, _ = validate(log().rename(columns={"qt_ms": " QT_MS "}))
    assert "qt_ms" in df


def test_assess_flags_formula_sensitive_and_units():
    df, _ = validate(log(creatinine=[1.0, 90.0], creatinine_unit=["mg/dL", "mg/dL"]))
    out = assess(df, 450, 470)
    assert list(out["Formula-sensitive"]) == ["yes", ""]   # 453 vs 420 flips; 438 vs 452 at 470 does not
    assert list(out["Unit check"]) == ["", "implausible for its unit"]


def test_umol_values_are_not_flagged():
    df, _ = validate(log(creatinine=[80.0, 1.0], creatinine_unit=["µmol/L", "umol/L"]))
    assert list(assess(df, 450, 470)["Unit check"]) == ["", "implausible for its unit"]


def test_kidney_formula_flip_flagged():
    # 75-year-old woman, 50 kg, creatinine 0.9 mg/dL:
    # Cockcroft-Gault = (140-75)*50/(72*0.9)*0.85 = 42.6 mL/min (below 60)
    # CKD-EPI 2021 = 66.7 mL/min/1.73m2 (above 60) -> the formulas disagree
    df, _ = validate(pd.DataFrame({"id": ["k"], "sex": ["F"], "qt_ms": [400], "heart_rate": [60],
                                   "age": [75], "weight_kg": [50], "creatinine": [0.9],
                                   "creatinine_unit": ["mg/dL"]}))
    out = assess(df, 450, 470, kidney_limit=60)
    assert out.loc[0, "CrCl Cockcroft-Gault"] == 43
    assert out.loc[0, "eGFR CKD-EPI 2021"] > 60
    assert out.loc[0, "Kidney formula-sensitive"] == "yes"


def test_kidney_skipped_when_unit_implausible():
    df, _ = validate(pd.DataFrame({"id": ["k"], "sex": ["M"], "qt_ms": [400], "heart_rate": [60],
                                   "age": [60], "weight_kg": [70], "creatinine": [90.0],
                                   "creatinine_unit": ["mg/dL"]}))
    out = assess(df, 450, 470)
    assert pd.isna(out.loc[0, "CrCl Cockcroft-Gault"]) and out.loc[0, "Kidney formula-sensitive"] == ""


def test_kidney_umol_converted():
    df, _ = validate(pd.DataFrame({"id": ["k"], "sex": ["M"], "qt_ms": [400], "heart_rate": [60],
                                   "age": [60], "weight_kg": [72], "creatinine": [88.4],
                                   "creatinine_unit": ["umol/L"]}))
    assert assess(df, 450, 470).loc[0, "CrCl Cockcroft-Gault"] == 80


def test_why_flagged_explains_each_reason():
    from sameheartbeat.screening import why_flagged
    df, _ = validate(pd.DataFrame({"id": ["a", "b"], "sex": ["M", "F"], "qt_ms": [360, 400], "heart_rate": [95, 60],
                                   "age": [60, 75], "weight_kg": [70, 50], "creatinine": [90.0, 0.9],
                                   "creatinine_unit": ["mg/dL", "mg/dL"]}))
    w = why_flagged(assess(df, 450, 470, 60), 60)
    assert "Heart: Bazett 453 ms (excluded) vs Fridericia 420 ms (eligible)" in w.loc[0, "Why flagged"]
    assert "Unit: creatinine 90" in w.loc[0, "Why flagged"]
    assert "Kidney: Cockcroft-Gault 43 vs CKD-EPI 67" in w.loc[1, "Why flagged"]
