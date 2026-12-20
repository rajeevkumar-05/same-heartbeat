from sameheartbeat.registry import classify


def test_named_formula():
    t = "* Mean QTcF > 470 ms on triplicate ECG"
    assert classify(t)["label"] == "named"


def test_misspelled_formula_counts_as_named():
    t = "* QTc interval >= 470 ms calculated using Fredericia's correction"
    assert classify(t)["label"] == "named"


def test_cutoff_without_formula():
    t = "* QTc > 450 msec in men or > 470 msec in women"
    assert classify(t)["label"] == "not_named"


def test_uncorrected_qt_is_not_a_qtc_rule():
    t = "* Absolute QT interval no greater than 460 msec"
    assert classify(t)["label"] == "no_cutoff"


def test_frederick_is_not_fridericia():
    t = "* QTc > 480 ms. Site: Frederick National Laboratory"
    assert classify(t)["label"] == "not_named"


def test_no_qt_rule():
    assert classify("* ECOG 0-1\n* Creatinine <= 1.5 x ULN")["label"] == "no_cutoff"
