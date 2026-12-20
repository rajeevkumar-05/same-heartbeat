"""Run the real app headless and check every tab renders without an exception."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_app_starts_without_errors():
    at = run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 4


def test_calculator_flags_disagreement():
    at = run()
    at.number_input(key="calc_qt").set_value(360)
    at.number_input(key="calc_hr").set_value(95)
    at.run()
    assert not at.exception
    assert any("disagree" in e.value for e in at.error)


def test_calculator_agreement():
    at = run()
    at.number_input(key="calc_qt").set_value(400)
    at.number_input(key="calc_hr").set_value(60)
    at.run()
    assert any("agree" in s.value for s in at.success)


def test_pasted_criteria_are_checked_offline():
    at = run()
    at.text_area(key="trial_text").set_value("Exclusion:\n* QTc > 470 msec on screening ECG")
    at.button(key="trial_go").click()
    at.run()
    assert not at.exception
    assert any("no formula named" in w.value for w in at.warning)


def test_bad_trial_id_is_explained_not_crashed():
    at = run()
    at.text_input(key="trial_id").set_value("hello")
    at.button(key="trial_go").click()
    at.run()
    assert not at.exception
    assert any("NCT" in w.value for w in at.warning)
