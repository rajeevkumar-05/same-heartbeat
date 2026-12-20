"""Small HTML helpers for the app. All outside text is escaped before it reaches the page."""

from __future__ import annotations

import html
import re

# Palette: reference slots 1-2 (validated). Same meaning on every chart.
FRID, BAZ = "#257de0", "#f47230"          # Fridericia = blue, Bazett = orange

LIMIT_RE = re.compile(r"(?<![\d.])([3-6]\d{2}\s*(?:milli\w*|msecs?|ms)?)(?![\w])", re.I)


def highlight(text: str) -> str:
    """Escape outside text, then mark QT limit numbers."""
    return LIMIT_RE.sub(r"<mark>\1</mark>", html.escape(text[:400]))


def rule_card(x: dict, nice: dict) -> str:
    cls = "warn" if x["rules"] == "qtc_unnamed" else "good" if x["rules"] == "qtc_named" else ""
    tags = (f"<span class='tag'>Rules: {nice[x['rules']]}</span>"
            f"<span class='tag'>ML model: {nice.get(x['ml'], '-')}</span>"
            + ("<span class='tag'>✓ readers agree</span>" if x["agree"]
               else "<span class='tag' style='background:#fde7e7;color:#a51d1e'>✗ readers disagree: check by hand</span>"))
    tiles = ""
    for s_ in x.get("real_ecg", []):
        tiles += (f"<div class='small' style='margin-top:10px'>If the limit is {s_['limit']} ms, on "
                  f"{s_['n']:,} real ECGs (not cancer patients):</div><div class='mini'>"
                  f"<div><b style='color:{BAZ}'>{s_['bazett_excluded_pct']}%</b>excluded by Bazett</div>"
                  f"<div><b style='color:{FRID}'>{s_['fridericia_excluded_pct']}%</b>excluded by Fridericia</div>"
                  f"<div><b>{s_['flip_pct']}%</b>get two different answers</div></div>")
    return f"<div class='rule {cls}'><div class='txt'>{highlight(x['text'])}</div>{tags}{tiles}</div>"
