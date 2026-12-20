import math

import pytest

from sameheartbeat import formulas as f


def test_rr_from_heart_rate():
    assert f.rr_seconds(60) == 1.0
    assert f.rr_seconds(120) == 0.5


def test_all_formulas_agree_at_60_bpm():
    # At RR = 1 s every correction leaves QT unchanged.
    assert set(f.all_qtc(400, 60).values()) == {400}


def test_fast_heart_bazett_overcorrects():
    # P-07 from the Same Heartbeat brief: QT 360 ms at 95 bpm.
    r = f.all_qtc(360, 95)
    assert r["Bazett"] == 453
    assert r["Fridericia"] == 420
    assert f.flips(r, 450)


def test_slow_heart_bazett_undercorrects():
    # P-12: QT 480 ms at 50 bpm.
    r = f.all_qtc(480, 50)
    assert r["Bazett"] == 438
    assert r["Fridericia"] == 452
    assert f.flips(r, 450)


def test_framingham_and_hodges_by_hand():
    # RR = 0.75 s (80 bpm): Framingham 400 + 154 * 0.25 = 438.5
    assert f.qtc(400, 80, "Framingham") == pytest.approx(438.5)
    # Hodges 400 + 1.75 * 20 = 435
    assert f.qtc(400, 80, "Hodges") == pytest.approx(435.0)


def test_rr_input_equals_hr_input():
    assert f.qtc(400, rr_s=0.75, formula="Bazett") == pytest.approx(f.qtc(400, 80, "Bazett"))


def test_limit_boundary_equal_passes():
    assert f.qtc_eligible(450, 450)
    assert not f.qtc_eligible(451, 450)


def test_sex_limits():
    assert f.qtc_limit("M") == 450
    assert f.qtc_limit("female") == 470
    with pytest.raises(ValueError):
        f.qtc_limit("x")


def test_no_flip_when_all_agree():
    assert not f.flips({"Bazett": 400, "Fridericia": 410}, 450)


def test_unknown_formula_rejected():
    with pytest.raises(ValueError):
        f.qtc(400, 60, "Made-up")


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        f.qtc(0, 60)
    with pytest.raises(ValueError):
        f.rr_seconds(0)


def test_creatinine_units():
    assert f.creatinine_mg_dl(1.0, "mg/dL") == 1.0
    assert f.creatinine_mg_dl(88.4, "µmol/L") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        f.creatinine_mg_dl(1.0, "g/L")


def test_cockcroft_gault_by_hand():
    # (140 - 60) * 72 / (72 * 1.0) = 80; female x 0.85 = 68
    assert f.cockcroft_gault(60, 72, 1.0, "M") == pytest.approx(80.0)
    assert f.cockcroft_gault(60, 72, 1.0, "F") == pytest.approx(68.0)


def test_ckd_epi_2021_by_hand():
    # Male, 50 y, SCr 1.0: 142 * (1/0.9)^-1.2 * 0.9938^50
    expected = 142 * (1 / 0.9) ** -1.2 * 0.9938 ** 50
    assert f.ckd_epi_2021(50, 1.0, "M") == pytest.approx(expected)
    assert 90 < expected < 93
    # Female below kappa uses alpha -0.241 and the 1.012 factor
    expected_f = 142 * (0.6 / 0.7) ** -0.241 * 0.9938 ** 40 * 1.012
    assert f.ckd_epi_2021(40, 0.6, "F") == pytest.approx(expected_f)


def test_unit_error_changes_kidney_verdict():
    # A creatinine of 90 umol/L read as 90 mg/dL collapses clearance: the Zadra-type error.
    right = f.cockcroft_gault(60, 70, f.creatinine_mg_dl(90, "umol/L"), "M")
    wrong = f.cockcroft_gault(60, 70, 90, "M")
    assert right > 60 and wrong < 1
    assert not math.isclose(right, wrong)
