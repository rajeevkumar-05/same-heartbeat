import pandas as pd

from sameheartbeat.checker import check, flip_share, limits_in


ECGS = pd.DataFrame({"QTcB": [453, 438, 400], "QTcF": [420, 452, 395]})


def test_limits_in_line():
    assert limits_in("QTc > 450 msec in men or > 470 msec in women") == [450, 470]
    assert limits_in("platelets 100000") == []


def test_flip_share():
    s = flip_share(ECGS, 450)
    assert s["flip_pct"] == round(2 / 3 * 100, 1)
    assert s["bazett_excluded_pct"] == round(1 / 3 * 100, 1)


def test_check_unnamed_trial():
    r = check("Inclusion:\n* ECOG 0-1\nExclusion:\n* QTc > 470 msec", ecgs=ECGS)
    assert r["verdict"]["status"] == "unnamed"
    qt = [x for x in r["lines"] if x["rules"] == "qtc_unnamed"][0]
    assert qt["limits"] == [470] and qt["real_ecg"][0]["limit"] == 470


def test_check_named_trial():
    r = check("Exclusion:\n* QTcF > 470 msec (Fridericia)")
    assert r["verdict"]["status"] == "named"


def test_check_partly_named():
    r = check("* QTc > 470 msec\n* ECGs read centrally using Fridericia correction")
    assert r["verdict"]["status"] == "partly"


def test_check_no_limit():
    assert check("* No congenital long QT syndrome")["verdict"]["status"] == "none"


def test_nct_normalised_and_validated():
    import pytest
    from sameheartbeat.checker import TrialLookupError, normalise_nct
    assert normalise_nct(" nct03321929 ") == "NCT03321929"
    with pytest.raises(TrialLookupError):
        normalise_nct("hello")


def test_huge_text_is_capped():
    r = check("* QTc > 470 msec\n" + "x" * 100_000)
    assert r["verdict"]["status"] == "unnamed"
