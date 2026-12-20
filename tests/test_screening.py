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
