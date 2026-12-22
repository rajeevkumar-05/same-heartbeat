"""Same Heartbeat: one ECG, two formulas, two answers about who gets into a cancer trial."""

from __future__ import annotations

import html
import json
import logging
import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sameheartbeat import formulas as F
from sameheartbeat.checker import MAX_TEXT, TrialLookupError, check, fetch_trial
from sameheartbeat.screening import MAX_ROWS, LogError, assess, sample_log, validate, why_flagged
from sameheartbeat.ui import BAZ, FRID, rule_card

APP = Path(__file__).resolve().parent / "app_data"
log = logging.getLogger("sameheartbeat")

# Palette: reference slots 1-2 (validated). Same meaning on every chart.
INK, INK2, GRID, NEUTRAL = "#191919", "#5f6673", "#e9ecf2", "#c9d3e3"

st.set_page_config(page_title="Same Heartbeat · QTc formula checker", page_icon="🫀", layout="wide",
                   menu_items={"About": "Same Heartbeat shows where cancer-trial eligibility depends on an "
                                        "unstated QTc formula. Not a medical device."})

st.markdown(f"""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.stApp {{ background: #f3f5fa; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }}
[class*="st-key-card"] {{ padding: 18px 20px !important; background: #fff; border-radius: 16px !important;
  border: 1px solid #e6e9f0 !important; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 16px rgba(16,24,40,.05); }}
.stTabs [data-baseweb="tab"] p {{ font-size: 1.02rem; font-weight: 600; }}
.hero {{ background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%); color: #fff;
  border-radius: 18px; padding: 26px 30px; margin-bottom: 14px; }}
.hero h1 {{ color: #fff; font-size: clamp(1.6rem, 3vw, 2.2rem); margin: 0 0 6px 0; letter-spacing: -.5px; padding: 0; }}
.hero p {{ color: #dbe9fb; font-size: 1.05rem; margin: 0; max-width: 900px; }}
.pill {{ display: inline-block; background: rgba(255,255,255,.16); color: #fff; border-radius: 999px;
  padding: 3px 12px; font-size: .8rem; margin: 12px 8px 0 0; }}
.kpi {{ background: #fff; border: 1px solid #e6e9f0; border-radius: 16px; padding: 18px 20px 16px; margin-bottom: 12px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 16px rgba(16,24,40,.05); }}
.kpi .label {{ color: {INK2}; font-size: .8rem; font-weight: 700; text-transform: uppercase; letter-spacing: .5px; }}
.kpi .value {{ color: {INK}; font-size: clamp(2rem, 3.4vw, 2.6rem); font-weight: 700; line-height: 1.1; margin: 6px 0 4px; }}
.kpi .sub {{ color: {INK2}; font-size: .86rem; min-height: 2.5em; }}
.meter {{ height: 8px; background: #e3edfb; border-radius: 999px; margin-top: 10px; overflow: hidden; }}
.meter > div {{ height: 100%; background: {FRID}; border-radius: 999px; }}
.card-title {{ font-weight: 700; color: {INK}; font-size: 1.06rem; margin-bottom: 2px; }}
.card-sub {{ color: {INK2}; font-size: .88rem; margin-bottom: 8px; }}
.verdict {{ border-radius: 14px; padding: 14px 18px; color: {INK}; border: 1px solid #e6e9f0; background: #fff; }}
.verdict .f {{ font-weight: 700; font-size: .95rem; }}
.verdict .q {{ font-size: 2rem; font-weight: 700; margin: 2px 0 4px; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 2px 10px; font-weight: 700; font-size: .85rem; }}
.ok {{ background: #e3f6e6; color: #006c10; }}
.no {{ background: #fde7e7; color: #a51d1e; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 5px 0 12px; vertical-align: 0; }}
.small {{ color: {INK2}; font-size: .82rem; }}
.steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin: 2px 0 14px; }}
.step {{ background: #fff; border: 1px solid #e6e9f0; border-radius: 14px; padding: 14px 16px; }}
.step .n {{ display: inline-block; width: 26px; height: 26px; border-radius: 50%; background: #e3edfb; color: #1b64be;
  font-weight: 700; text-align: center; line-height: 26px; margin-right: 8px; }}
.step .h {{ font-weight: 700; color: {INK}; }}
.step .d {{ color: {INK2}; font-size: .86rem; margin-top: 6px; }}
.rule {{ border: 1px solid #e6e9f0; border-left: 5px solid #c9d3e3; border-radius: 12px; padding: 12px 14px; margin: 10px 0; }}
.rule.warn {{ border-left-color: {BAZ}; }}
.rule.good {{ border-left-color: #0aac23; }}
.rule .txt {{ color: {INK}; font-size: .95rem; }}
.rule mark {{ background: #fff1c2; color: {INK}; padding: 0 3px; border-radius: 4px; font-weight: 700; }}
.tag {{ display: inline-block; border-radius: 999px; padding: 1px 9px; font-size: .78rem; font-weight: 600;
  background: #eef1f6; color: {INK2}; margin: 8px 6px 0 0; }}
.mini {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }}
.mini div {{ background: #f7f9fc; border-radius: 10px; padding: 8px 10px; font-size: .8rem; color: {INK2}; }}
.mini b {{ display: block; font-size: 1.3rem; color: {INK}; }}
.foot {{ color: {INK2}; font-size: .8rem; text-align: center; margin-top: 26px; }}
</style>
""", unsafe_allow_html=True)


# ---------- data (loaded once per server, shared by all visitors) ----------
@st.cache_data(show_spinner=False)
def load_ecgs() -> pd.DataFrame:
    return pd.read_csv(APP / "ptbxl_qtc.csv.gz")


@st.cache_data(show_spinner=False)
def load_json(name: str):
    return json.loads((APP / name).read_text())


@st.cache_resource(show_spinner=False)
def load_model():
    return pickle.loads((APP / "qt_line_model.pkl").read_bytes())


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=500)
def cached_trial(nct: str) -> dict:
    return fetch_trial(nct)


ecgs = load_ecgs()
res = load_json("ptbxl_results.json")
reg = load_json("registry_summary.json")
reg_rows = pd.DataFrame(load_json("registry.json"))
ev = load_json("classifier_eval.json")
beat = load_json("beat_00248.json")
borad = res["borad_limits"]


def styled(c: alt.Chart, height: int = 280, desc: str = "") -> alt.Chart:
    """Card-ready chart; desc becomes the chart's screen-reader label."""
    return (c.properties(height=height, description=desc)
            .configure(background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domain=False, tickColor=GRID,
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(disable=True))


def dot(color: str, label: str) -> str:
    return f"<span class='dot' style='background:{color}'></span>{label}"


def kpi(label: str, value: str, sub: str, pct: float | None = None) -> str:
    meter = (f"<div class='meter' role='img' aria-label='{pct:.0f} percent'><div style='width:{min(max(pct, 0), 100):.1f}%'></div></div>"
             if pct is not None else "")
    return f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}</div><div class='sub'>{sub}</div>{meter}</div>"


def card(key: str):
    return st.container(border=True, key=f"card_{key}")


def safe(section: str):
    """Show a friendly message instead of a stack trace if one section fails."""
    class _Guard:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc is not None:
                log.exception("section %s failed", section)
                st.error(f"This section could not be shown ({section}). The rest of the page still works.")
                return True
    return _Guard()


# ---------- hero ----------
st.markdown(f"""
<div class="hero">
  <h1>🫀 Same Heartbeat</h1>
  <p>Before a cancer trial, a heart tracing decides who may take part. The same heartbeat can pass or fail
  depending on which correction formula the ECG machine uses, and many trial rules never say which one.</p>
  <span class="pill">{borad['n_ecgs']:,} real ECGs · PhysioNet PTB-XL+</span>
  <span class="pill">{reg['n_with_qtc_cutoff']:,} cancer trials · ClinicalTrials.gov</span>
  <span class="pill">No patient data stored</span>
</div>""", unsafe_allow_html=True)

tab_over, tab_trial, tab_log, tab_method = st.tabs(
    ["📊 Overview", "🔎 Check a trial", "🧾 Check a screening log", "📚 Method & sources"])

# ======================= OVERVIEW =======================
with tab_over, safe("overview"):
    fast = borad["by_heart_rate"][">100"]
    t = ev["test"]
    k = st.columns(4)
    k[0].markdown(kpi("ECGs with two answers", f"{borad['bazett_vs_fridericia_flip_pct']:.1f}%",
                      f"{borad['bazett_vs_fridericia_flip_n']:,} of {borad['n_ecgs']:,} flip between Bazett and Fridericia at 450/470 ms",
                      borad["bazett_vs_fridericia_flip_pct"]), unsafe_allow_html=True)
    k[1].markdown(kpi("At a fast heart rate", f"{fast['bazett_vs_fridericia_flip_pct']:.1f}%",
                      f"of {fast['n']:,} ECGs above 100 bpm get two different verdicts",
                      fast["bazett_vs_fridericia_flip_pct"]), unsafe_allow_html=True)
    k[2].markdown(kpi("Trials that never say which", f"{reg['not_named_pct']:.1f}%",
                      f"{reg['n_not_named']:,} of {reg['n_with_qtc_cutoff']:,} cancer trials with a QTc limit name no formula",
                      reg["not_named_pct"]), unsafe_allow_html=True)
    k[3].markdown(kpi("Reader accuracy", f"{t['ml']['accuracy'] * 100:.1f}%",
                      f"ML model on {t['n_lines']} separately labelled lines from trials it never saw",
                      t["ml"]["accuracy"] * 100), unsafe_allow_html=True)

    st.markdown(f"""<div class="steps">
      <div class="step"><span class="n">1</span><span class="h">Measure</span>
        <div class="d">Recompute QTc four ways on {borad['n_ecgs']:,} real ECGs and count who flips.</div></div>
      <div class="step"><span class="n">2</span><span class="h">Audit</span>
        <div class="d">Read the heart rules of {reg['n_with_qtc_cutoff']:,} cancer trials: does each name its formula?</div></div>
      <div class="step"><span class="n">3</span><span class="h">Check</span>
        <div class="d">Paste any trial or upload a screening log to see which decisions depend on an unstated formula.</div></div>
    </div>""", unsafe_allow_html=True)

    left, right = st.columns([1.15, 1])
    with left, card("beat"):
        ex = ecgs.loc[ecgs.ecg_id == beat["ecg_id"]].iloc[0]
        st.markdown("<div class='card-title'>One real heartbeat, two verdicts</div>"
                    f"<div class='card-sub'>ECG #{beat['ecg_id']} from PTB-XL: a man aged {int(ex.age)}, heart rate "
                    f"{ex.HR:.0f} bpm. Shaded: the QT interval the machine measured ({int(ex.QT)} ms).</div>",
                    unsafe_allow_html=True)
        bd = pd.DataFrame({"Time (ms)": beat["t_ms"], "mV": beat["mv"]})
        bd = bd[bd["Time (ms)"].between(250, 950)]
        band = alt.Chart(pd.DataFrame({"a": [beat["qrs_on_ms"]], "b": [beat["t_off_ms"]]})).mark_rect(
            color=FRID, opacity=.10).encode(x=alt.X("a:Q", scale=alt.Scale(domain=[250, 950], nice=False, zero=False)), x2="b:Q", tooltip=alt.value(None))
        trace = alt.Chart(bd).mark_line(strokeWidth=2, color=INK).encode(
            x=alt.X("Time (ms):Q", title="Time (ms)", scale=alt.Scale(domain=[250, 950], nice=False)),
            y=alt.Y("mV:Q", title="Lead II (mV)"),
            tooltip=[alt.Tooltip("Time (ms):Q", format=".0f"), alt.Tooltip("mV:Q", format=".2f")])
        qt_lbl = alt.Chart(pd.DataFrame({"x": [(beat["qrs_on_ms"] + beat["t_off_ms"]) / 2], "y": [max(beat["mv"]) * .98],
                                         "t": [f"QT = {int(ex.QT)} ms"]})).mark_text(fontWeight="bold", color=FRID,
                                                                                    fontSize=13).encode(x="x:Q", y="y:Q", text="t:N", tooltip=alt.value(None))
        st.altair_chart(styled(alt.layer(band, trace, qt_lbl), 190, "ECG lead II heartbeat with the 364 millisecond QT interval shaded"), width="stretch")
        c1, c2 = st.columns(2)
        for col, name, val, color in [(c1, "Bazett", int(ex.QTcB), BAZ), (c2, "Fridericia", int(ex.QTcF), FRID)]:
            ok = val <= 450
            col.markdown(f"<div class='verdict' style='border-top:5px solid {color}'>"
                         f"<div class='f'>{name} QTc</div><div class='q'>{val} ms</div>"
                         f"<span class='badge {'ok' if ok else 'no'}'>{'✓ Eligible' if ok else '✗ Excluded'}</span>"
                         f"</div>", unsafe_allow_html=True)
        st.markdown("<p class='small' style='margin-top:10px'>Limit for men: 450 ms, as used by Borad et al. 2013. "
                    "Beat: GE 12SL median beat, PTB-XL+ (CC BY 4.0).</p>", unsafe_allow_html=True)

    with right, card("calc"):
        st.markdown("<div class='card-title'>Try it</div>"
                    "<div class='card-sub'>Enter any QT and heart rate. Values stay in your browser session.</div>",
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        qt = a.number_input("QT (ms)", 200, 800, 360, 5, key="calc_qt")
        hr = b.number_input("Heart rate (bpm)", 20, 250, 95, 1, key="calc_hr")
        a2, b2 = st.columns(2)
        sex = a2.radio("Sex", ["Male", "Female"], horizontal=True, key="calc_sex")
        limit = b2.number_input("Trial limit (ms)", 400, 550, 450 if sex == "Male" else 470, 5, key="calc_limit")
        r = F.all_qtc(qt, hr)
        st.dataframe(pd.DataFrame({"Formula": list(r), "QTc (ms)": list(r.values()),
                                   "Verdict": ["✓ Eligible" if v <= limit else "✗ Excluded" for v in r.values()]}),
                     hide_index=True, width="stretch")
        if F.flips(r, limit):
            st.error("The formulas disagree: this person's eligibility depends on the machine.", icon="⚠️")
        else:
            st.success("All four formulas agree for this heartbeat.", icon="✅")

    c3, c4 = st.columns(2)
    with c3, card("bands"):
        st.markdown("<div class='card-title'>Excluded, by heart rate</div>"
                    f"<div class='card-sub'>% of real ECGs over the 450/470 ms limit · {dot(BAZ, 'Bazett')}{dot(FRID, 'Fridericia')}</div>",
                    unsafe_allow_html=True)
        rows = []
        for band_name, v in borad["by_heart_rate"].items():
            for name, key in (("Bazett", "ineligible_bazett_pct"), ("Fridericia", "ineligible_fridericia_pct")):
                rows.append({"Heart rate": band_name + " bpm", "Formula": name, "Excluded %": v[key], "ECGs": v["n"]})
        d = pd.DataFrame(rows)
        order = ["<60 bpm", "60-80 bpm", "80-100 bpm", ">100 bpm"]
        bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26).encode(
            x=alt.X("Heart rate:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Formula:N", sort=["Bazett", "Fridericia"]),
            y=alt.Y("Excluded %:Q", title="% excluded", scale=alt.Scale(domain=[0, 52])),
            color=alt.Color("Formula:N", scale=alt.Scale(domain=["Bazett", "Fridericia"], range=[BAZ, FRID])),
            tooltip=["Heart rate", "Formula", alt.Tooltip("Excluded %:Q", format=".1f"), alt.Tooltip("ECGs:Q", format=",")])
        labels = bars.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Excluded %:Q", format=".0f"), color=alt.value(INK))
        st.altair_chart(styled(alt.layer(bars, labels), desc="Bar chart: percent of ECGs excluded by Bazett and by Fridericia in four heart-rate bands; Bazett rises from 6 to 45 percent, Fridericia stays near 9 percent"), width="stretch")
        st.markdown(f"<span class='small'>Bazett excludes far more people at fast heart rates; Fridericia stays near "
                    f"{fast['ineligible_fridericia_pct']:.0f}%.</span>", unsafe_allow_html=True)
        with st.expander("Data table"):
            st.dataframe(d, hide_index=True, width="stretch")

    with c4, card("scatter"):
        st.markdown("<div class='card-title'>Where the two formulas split</div>"
                    f"<div class='card-sub'>2,500 real ECGs from men · limit 450 ms · {dot(BAZ, 'Bazett only excludes')}"
                    f"{dot(FRID, 'Fridericia only excludes')}{dot(NEUTRAL, 'same answer')}</div>",
                    unsafe_allow_html=True)
        men = ecgs[ecgs.sex == "M"].sample(2500, random_state=1).copy()
        men["Result"] = np.where((men.QTcB > 450) & (men.QTcF <= 450), "Bazett only excludes",
                                 np.where((men.QTcB <= 450) & (men.QTcF > 450), "Fridericia only excludes", "Same answer"))
        dom = ["Same answer", "Bazett only excludes", "Fridericia only excludes"]
        pts = alt.Chart(men).mark_circle(size=36, opacity=.8, stroke="#ffffff", strokeWidth=1, aria=False).encode(
            x=alt.X("QTcF:Q", title="Fridericia QTc (ms)", scale=alt.Scale(domain=[340, 540], clamp=True)),
            y=alt.Y("QTcB:Q", title="Bazett QTc (ms)", scale=alt.Scale(domain=[340, 560], clamp=True)),
            color=alt.Color("Result:N", scale=alt.Scale(domain=dom, range=[NEUTRAL, BAZ, FRID])),
            order=alt.Order("order:Q"),
            tooltip=[alt.Tooltip("ecg_id:Q", title="ECG"), alt.Tooltip("HR:Q", format=".0f"), "QT", "QTcB", "QTcF", "Result"]
        ).transform_calculate(order="datum.Result == 'Same answer' ? 0 : 1")
        rules = alt.Chart(pd.DataFrame({"v": [450]}))
        st.altair_chart(styled(desc="Scatter of Bazett against Fridericia QTc for 2,500 ECGs from men, with 450 millisecond limit lines; points excluded by only one formula are highlighted", c=alt.layer(pts, rules.mark_rule(strokeDash=[4, 4], color=INK2).encode(x="v:Q", tooltip=alt.value(None)),
                                         rules.mark_rule(strokeDash=[4, 4], color=INK2).encode(y="v:Q", tooltip=alt.value(None)))), width="stretch")
        counts = men.Result.value_counts().reindex(dom, fill_value=0)
        st.markdown(f"<span class='small'>In this sample: {counts['Bazett only excludes']} excluded by Bazett only, "
                    f"{counts['Fridericia only excludes']} by Fridericia only.</span>", unsafe_allow_html=True)
        with st.expander("Data table"):
            st.dataframe(counts.rename("ECGs").reset_index().rename(columns={"index": "Result"}), hide_index=True, width="stretch")

    c5, c6 = st.columns([1.3, 1])
    with c5, card("years"):
        st.markdown("<div class='card-title'>Trials whose QTc limit names no formula, by start year</div>"
                    "<div class='card-sub'>Improving, but still about 1 in 3 new trials.</div>", unsafe_allow_html=True)
        yr = pd.DataFrame([{"Start years": k_, "Not named %": v["not_named_pct"], "Trials": v["n_with_cutoff"]}
                           for k_, v in reg["by_start_year"].items()])
        line = alt.Chart(yr).mark_line(strokeWidth=2, color=FRID,
                                       point=alt.OverlayMarkDef(size=80, filled=True, color=FRID)).encode(
            x=alt.X("Start years:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Not named %:Q", title="% of trials", scale=alt.Scale(domain=[0, 100])),
            tooltip=["Start years", alt.Tooltip("Not named %:Q", format=".1f"), alt.Tooltip("Trials:Q", format=",")])
        txt = line.mark_text(dy=-14, fontSize=12).encode(text=alt.Text("Not named %:Q", format=".0f"), color=alt.value(INK))
        st.altair_chart(styled(alt.layer(line, txt), 260, "Line chart: percent of trials with a QTc limit that name no formula, falling from 76 percent in 2000-2009 to 32 percent in 2023-2026"), width="stretch")
        with st.expander("Data table"):
            st.dataframe(yr, hide_index=True, width="stretch")

    with c6, card("sponsor"):
        st.markdown("<div class='card-title'>By sponsor type</div>"
                    "<div class='card-sub'>% of trials with a QTc limit and no formula named.</div>", unsafe_allow_html=True)
        names = {"INDUSTRY": "Industry", "OTHER": "Academic / other", "NIH": "NIH", "OTHER_GOV": "Other government"}
        sp = pd.DataFrame([{"Sponsor": names[k_], "Not named %": v["not_named_pct"], "Trials": v["n_with_cutoff"]}
                           for k_, v in reg["by_sponsor_class"].items()]).sort_values("Not named %", ascending=False)
        hb = alt.Chart(sp).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=22, color=FRID).encode(
            y=alt.Y("Sponsor:N", sort=sp.Sponsor.tolist(), title=None),
            x=alt.X("Not named %:Q", title="% of trials", scale=alt.Scale(domain=[0, 100])),
            tooltip=["Sponsor", alt.Tooltip("Not named %:Q", format=".1f"), alt.Tooltip("Trials:Q", format=",")])
        ht = hb.mark_text(align="left", dx=6, fontSize=12).encode(text=alt.Text("label:N"), color=alt.value(INK)).transform_calculate(
            label="format(datum['Not named %'], '.0f') + '%  (n=' + format(datum.Trials, ',') + ')'")
        st.altair_chart(styled(alt.layer(hb, ht), 260, "Bar chart: percent of trials naming no formula by sponsor type"), width="stretch")
        st.markdown("<span class='small'>Small groups (NIH, other government) have wide uncertainty.</span>",
                    unsafe_allow_html=True)

# ======================= CHECK A TRIAL =======================
with tab_trial, safe("trial checker"):
    with card("trial_in"):
        st.markdown("<div class='card-title'>Check any trial's heart rules</div>"
                    "<div class='card-sub'>Enter a ClinicalTrials.gov ID or paste eligibility text. Two readers "
                    "(fixed rules and a machine-learning model) mark every QT line; where they disagree, a person should check.</div>",
                    unsafe_allow_html=True)
        ex_rows = pd.concat([reg_rows[reg_rows.label == "not_named"].sort_values("nct").head(5),
                             reg_rows[reg_rows.label == "named"].sort_values("nct").head(2)])
        titles = {r.nct: f"{r.nct} · {r.title[:70]}" + (" (names a formula)" if r.label == "named" else "")
                  for r in ex_rows.itertuples()}
        cc1, cc2 = st.columns(2)
        pick = cc1.selectbox("Example trials", ["(none)"] + list(titles), key="trial_pick",
                             format_func=lambda x: titles.get(x, "(choose an example)"))
        nct = cc2.text_input("Trial ID", "" if pick == "(none)" else pick, placeholder="NCT01234567", key="trial_id")
        text = st.text_area("…or paste eligibility criteria (used instead of the ID)", height=110, max_chars=MAX_TEXT,
                            placeholder="Exclusion criteria:\n* QTc > 470 msec on screening ECG", key="trial_text")
        go = st.button("Check trial", type="primary", key="trial_go")
    if go:
        criteria, title = text, "Pasted criteria"
        if not text.strip():
            try:
                with st.spinner("Fetching from ClinicalTrials.gov…"):
                    t_ = cached_trial(nct)
                criteria, title = t_["criteria"], f"{t_['nct']} · {t_['title']}"
            except TrialLookupError as e:
                st.warning(str(e), icon="⚠️")
                criteria = ""
        if criteria.strip():
            out = check(criteria, load_model(), ecgs)
            v = out["verdict"]
            with card("trial_out"):
                st.markdown(f"<div class='card-title'>{html.escape(title)}</div>", unsafe_allow_html=True)
                icon = {"none": "ℹ️", "named": "✅", "partly": "⚠️", "unnamed": "⚠️"}[v["status"]]
                (st.success if v["status"] in ("named", "none") else st.warning)(v["text"], icon=icon)
                nice = {"qtc_named": "Limit · formula named", "qtc_unnamed": "Limit · NO formula", "other": "No limit"}
                show = [x for x in out["lines"] if x["rules"] != "other" or x["ml"] not in (None, "other")]
                for x in show:
                    st.markdown(rule_card(x, nice), unsafe_allow_html=True)

# ======================= SCREENING LOG =======================
with tab_log, safe("screening log"):
    with card("log_in"):
        st.markdown("<div class='card-title'>Check a screening log</div>"
                    f"<div class='card-sub'>Upload a CSV with columns <b>id, sex, qt_ms, heart_rate</b> (optional: creatinine, "
                    f"creatinine_unit, age, weight_kg), up to {MAX_ROWS:,} rows. It is processed in memory and never stored. "
                    f"Do not upload names or other identifiers.</div>", unsafe_allow_html=True)
        up = st.file_uploader("Screening log CSV", type="csv", key="log_file")
        s1, s2, s3 = st.columns(3)
        lim_m = s1.number_input("QTc limit, men (ms)", 400, 550, 450, 5, key="log_lim_m")
        lim_f = s2.number_input("QTc limit, women (ms)", 400, 550, 470, 5, key="log_lim_f")
        lim_k = s3.number_input("Kidney limit (mL/min)", 15, 120, 60, 5, key="log_lim_k",
                                help="Patients need kidney function at or above this. Compared with "
                                     "Cockcroft-Gault (needs age and weight) and CKD-EPI 2021.")
        tmpl = sample_log(ecgs).head(3)[["id", "sex", "qt_ms", "heart_rate", "age", "weight_kg",
                                         "creatinine", "creatinine_unit"]]
        st.download_button("Download a template CSV", tmpl.to_csv(index=False), "screening_log_template.csv",
                           "text/csv", key="log_tmpl")
    try:
        if up is not None:
            raw = pd.read_csv(up, nrows=MAX_ROWS + 1)
            source = f"your file · {html.escape(up.name)}"
        else:
            raw = sample_log(ecgs)
            source = "sample: real PTB-XL QT and heart rate; creatinine, weight and two unit errors are made up"
        df, notes = validate(raw)
        out = assess(df, lim_m, lim_f, lim_k)
        n_flip = int((out["Formula-sensitive"] == "yes").sum())
        n_kid = int((out.get("Kidney formula-sensitive", pd.Series(dtype=str)) == "yes").sum())
        n_unit = int((out.get("Unit check", pd.Series(dtype=str)) != "").sum())
        m = st.columns(4)
        m[0].markdown(kpi("Patients checked", f"{len(out)}", source), unsafe_allow_html=True)
        m[1].markdown(kpi("Heart: formula-sensitive", f"{n_flip}", "QTc verdict changes between Bazett and Fridericia",
                          100 * n_flip / len(out)), unsafe_allow_html=True)
        m[2].markdown(kpi("Kidney: formula-sensitive", f"{n_kid}",
                          f"pass by one kidney formula, fail by the other at {lim_k} mL/min",
                          100 * n_kid / len(out)), unsafe_allow_html=True)
        m[3].markdown(kpi("Unit warnings", f"{n_unit}", "creatinine implausible for the unit written",
                          100 * n_unit / len(out)), unsafe_allow_html=True)
        for n_ in notes:
            st.info(n_, icon="ℹ️")
        with card("log_out"):
            blank = pd.Series("", index=out.index)
            flag = ((out["Formula-sensitive"] == "yes") | (out.get("Unit check", blank) != "")
                    | (out.get("Kidney formula-sensitive", blank) == "yes"))
            st.markdown("<div class='card-title'>Needs a second look</div>", unsafe_allow_html=True)
            if flag.any():
                st.dataframe(why_flagged(out[flag], lim_k), hide_index=True, width="stretch",
                             column_config={"id": st.column_config.TextColumn(width=70),
                                            "sex": st.column_config.TextColumn(width=50),
                                            "Why flagged": st.column_config.TextColumn(width=1100)})
            else:
                st.success("Nothing flagged.", icon="✅")
            st.download_button("Download checked log", out.to_csv(index=False), "screening_log_checked.csv",
                               "text/csv", key="log_dl")
            with st.expander("Full log"):
                st.dataframe(out, hide_index=True, width="stretch")
    except LogError as e:
        st.warning(str(e), icon="⚠️")
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError):
        st.warning("That file could not be read as a CSV. Try the template.", icon="⚠️")

# ======================= METHOD =======================
with tab_method, safe("method"), card("method"):
    st.markdown(f"""
**Real ECGs.** PTB-XL+ v1.0.1 features from GE's Marquette 12SL algorithm, joined to PTB-XL v1.0.3 age and sex
(PhysioNet, CC BY 4.0; doi 10.13026/g6h6-7g88). {borad['n_ecgs']:,} adult ECGs from {borad['n_patients']:,} people.
QTc recomputed with Bazett, Fridericia, Framingham and Hodges; our Fridericia matches 12SL's own value within 2 ms on
{res['engine_check']['QTcF_vs_12SL']['share_within_2ms'] * 100:.2f}% of ECGs. Limits 450 ms (men) / 470 ms (women), as in
Borad et al., *Invest New Drugs* 2013. **These are not cancer patients**: the numbers show how much the formula choice
matters, not how many trial patients were misclassified.

**Trial rules.** {reg['n_trials_pulled']:,} cancer studies from the ClinicalTrials.gov API v2 whose eligibility text mentions
QT (pulled 20 Dec 2026). A trial counts as "not named" if it sets a QT/QTc limit and no formula appears anywhere in its
registry criteria. The full protocol may still name one.

**Readers.** Fixed rules, plus a TF-IDF + logistic-regression model trained on {ev['n_train_lines']:,} lines labelled by
the rules. On {ev['test']['n_lines']} separately labelled lines from 120 trials held out from training and tuning: rules
{ev['test']['rules']['accuracy'] * 100:.1f}%, model {ev['test']['ml']['accuracy'] * 100:.1f}%. The labels were assigned
line by line by an AI assistant (Claude), not by clinical experts, and are published for checking (data/hand_labels.json).

**Documented harm.** FDA warning letter to Joseph A. Zadra, MD, 14 Oct 2021: an enrolled subject did not meet inclusion
criteria and received study drug after a study coordinator's error converting laboratory values.

**Privacy.** Uploaded logs are processed in memory for your session only and never written to disk. Trial lookups go to
the public ClinicalTrials.gov API.

**What this is not.** Not a medical device and not medical advice. It never decides eligibility; it shows where a
decision depends on an unstated choice.

**Built with** Python, pandas, NumPy, scikit-learn, Altair and Streamlit during GenHacks 2026. Code written with help from
Claude (Anthropic).
""")

st.markdown("<div class='foot'>Same Heartbeat · data: PhysioNet PTB-XL / PTB-XL+ (CC BY 4.0), ClinicalTrials.gov · "
            "not a medical device</div>", unsafe_allow_html=True)
