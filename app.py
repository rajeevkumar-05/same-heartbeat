"""Same Heartbeat: one ECG, two formulas, two answers about who gets into a cancer trial."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sameheartbeat import formulas as F
from sameheartbeat.checker import check, explain_flip, fetch_trial

APP = Path(__file__).resolve().parent / "app_data"

# Palette: reference slots 1-2 (validated), fixed meaning on every chart.
FRID, BAZ = "#257de0", "#f47230"          # Fridericia = blue, Bazett = orange
INK, INK2, GRID = "#191919", "#666666", "#e9ecf2"
GOOD, CRIT, WARN = "#0aac23", "#dc3c3d", "#fbb315"

st.set_page_config(page_title="Same Heartbeat", page_icon="🫀", layout="wide")

st.markdown(f"""
<style>
.stApp {{ background: #f3f5fa; }}
.block-container {{ padding-top: 1.2rem; max-width: 1320px; }}
[class*="st-key-card"] {{ padding: 18px 20px !important; background: #fff; border-radius: 16px !important;
  border: 1px solid #e6e9f0 !important; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 16px rgba(16,24,40,.05); }}
.hero {{ background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%); color: #fff;
  border-radius: 18px; padding: 26px 30px; margin-bottom: 18px; }}
.hero h1 {{ color: #fff; font-size: 2.1rem; margin: 0 0 6px 0; letter-spacing: -.5px; }}
.hero p {{ color: #dbe9fb; font-size: 1.05rem; margin: 0; max-width: 900px; }}
.pill {{ display: inline-block; background: rgba(255,255,255,.16); color: #fff; border-radius: 999px;
  padding: 3px 12px; font-size: .8rem; margin: 12px 8px 0 0; }}
.kpi {{ background: #fff; border: 1px solid #e6e9f0; border-radius: 16px; padding: 18px 20px 16px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 16px rgba(16,24,40,.05); height: 100%; }}
.kpi .label {{ color: {INK2}; font-size: .85rem; font-weight: 600; text-transform: uppercase; letter-spacing: .4px; }}
.kpi .value {{ color: {INK}; font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 6px 0 4px; }}
.kpi .sub {{ color: {INK2}; font-size: .85rem; min-height: 2.4em; }}
.meter {{ height: 8px; background: #e3edfb; border-radius: 999px; margin-top: 10px; overflow: hidden; }}
.meter > div {{ height: 100%; background: {FRID}; border-radius: 999px; }}
.card-title {{ font-weight: 700; color: {INK}; font-size: 1.05rem; margin-bottom: 2px; }}
.card-sub {{ color: {INK2}; font-size: .86rem; margin-bottom: 8px; }}
.verdict {{ border-radius: 14px; padding: 16px 18px; color: {INK}; border: 1px solid #e6e9f0; }}
.verdict .f {{ font-weight: 700; font-size: .95rem; }}
.verdict .q {{ font-size: 2.2rem; font-weight: 700; margin: 4px 0; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 2px 10px; font-weight: 700; font-size: .85rem; }}
.ok {{ background: #e3f6e6; color: #006c10; }}
.no {{ background: #fde7e7; color: #a51d1e; }}
.legend-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 6px 0 12px; }}
.small {{ color: {INK2}; font-size: .8rem; }}
</style>
""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_data
def load_ecgs() -> pd.DataFrame:
    return pd.read_csv(APP / "ptbxl_qtc.csv.gz")


@st.cache_data
def load_json(name: str):
    return json.loads((APP / name).read_text())


@st.cache_resource
def load_model():
    return pickle.loads((APP / "qt_line_model.pkl").read_bytes())


ecgs = load_ecgs()
res = load_json("ptbxl_results.json")
reg = load_json("registry_summary.json")
reg_rows = pd.DataFrame(load_json("registry.json"))
ev = load_json("classifier_eval.json")
borad = res["borad_limits"]


def base_chart(c: alt.Chart, height: int = 280) -> alt.Chart:
    return (c.properties(height=height)
            .configure(background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domain=False,
                            tickColor=GRID, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(disable=True))


def legend_html() -> str:
    return (f"<span class='legend-dot' style='background:{BAZ}'></span>Bazett"
            f"<span class='legend-dot' style='background:{FRID}'></span>Fridericia")


def kpi(label: str, value: str, sub: str, pct: float | None = None) -> str:
    meter = f"<div class='meter'><div style='width:{min(max(pct,0),100):.1f}%'></div></div>" if pct is not None else ""
    return f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}</div><div class='sub'>{sub}</div>{meter}</div>"


# ---------- hero ----------
st.markdown(f"""
<div class="hero">
  <h1>🫀 Same Heartbeat</h1>
  <p>Before a cancer trial, a heart tracing decides who may take part. The same heartbeat can pass or fail
  depending on which correction formula the ECG machine uses, and many trial rules never say which one.</p>
  <span class="pill">{borad['n_ecgs']:,} real ECGs · PhysioNet PTB-XL+</span>
  <span class="pill">{reg['n_with_qtc_cutoff']:,} cancer trials · ClinicalTrials.gov</span>
  <span class="pill">Everything recomputed live · no patient data</span>
</div>""", unsafe_allow_html=True)

tab_over, tab_trial, tab_log, tab_method = st.tabs(
    ["📊 Overview", "🔎 Check a trial", "🧾 Check a screening log", "📚 Method & sources"])

# ======================= OVERVIEW =======================
with tab_over:
    k = st.columns(4)
    fast = borad["by_heart_rate"][">100"]
    k[0].markdown(kpi("ECGs with two answers", f"{borad['bazett_vs_fridericia_flip_pct']:.1f}%",
                      f"{borad['bazett_vs_fridericia_flip_n']:,} of {borad['n_ecgs']:,} flip between Bazett and Fridericia at 450/470 ms",
                      borad["bazett_vs_fridericia_flip_pct"]), unsafe_allow_html=True)
    k[1].markdown(kpi("At a fast heart rate", f"{fast['bazett_vs_fridericia_flip_pct']:.1f}%",
                      f"of {fast['n']:,} ECGs above 100 bpm get two different verdicts",
                      fast["bazett_vs_fridericia_flip_pct"]), unsafe_allow_html=True)
    k[2].markdown(kpi("Trials that never say which", f"{reg['not_named_pct']}%",
                      f"{reg['n_not_named']:,} of {reg['n_with_qtc_cutoff']:,} cancer trials with a QTc limit name no formula",
                      reg["not_named_pct"]), unsafe_allow_html=True)
    t = ev["test"]
    k[3].markdown(kpi("Reader accuracy", f"{t['ml']['accuracy']*100:.1f}%",
                      f"ML model on {t['n_lines']} hand-labelled lines from trials it never saw",
                      t["ml"]["accuracy"] * 100), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.15, 1])
    with left, st.container(border=True, key="card1"):
        st.markdown("<div class='card-title'>One real heartbeat, two verdicts</div>"
                    "<div class='card-sub'>A real PTB-XL ECG. Same QT, same heart rate, same patient.</div>",
                    unsafe_allow_html=True)
        flips = ecgs[(ecgs.sex == "M") & (ecgs.QTcB > 450) & (ecgs.QTcF <= 450) & ecgs.HR.between(94, 100)]
        ex = flips.sort_values("ecg_id").iloc[0]
        c1, c2 = st.columns(2)
        for col, name, val, color in [(c1, "Bazett", int(ex.QTcB), BAZ), (c2, "Fridericia", int(ex.QTcF), FRID)]:
            ok = val <= 450
            col.markdown(f"<div class='verdict' style='border-top:5px solid {color}'>"
                         f"<div class='f'>{name}</div><div class='q'>{val} ms</div>"
                         f"<span class='badge {'ok' if ok else 'no'}'>{'✓ Eligible' if ok else '✗ Excluded'}</span>"
                         f"</div>", unsafe_allow_html=True)
        st.markdown(f"<p class='small' style='margin-top:10px'>ECG #{int(ex.ecg_id)} · man, {int(ex.age)} y · "
                    f"QT {int(ex.QT)} ms · heart rate {ex.HR:.0f} bpm · limit for men 450 ms "
                    f"(the threshold used by Borad et al. 2013).</p>", unsafe_allow_html=True)

    with right, st.container(border=True, key="card2"):
        st.markdown("<div class='card-title'>Try it</div>"
                    "<div class='card-sub'>Enter any QT and heart rate.</div>", unsafe_allow_html=True)
        a, b = st.columns(2)
        qt = a.number_input("QT (ms)", 250, 700, 360, 5)
        hr = b.number_input("Heart rate (bpm)", 30, 180, 95, 1)
        a2, b2 = st.columns(2)
        sex = a2.radio("Sex", ["Male", "Female"], horizontal=True)
        limit = b2.number_input("Trial limit (ms)", 400, 520, 450 if sex == "Male" else 470, 5)
        r = F.all_qtc(qt, hr)
        rows = pd.DataFrame({"Formula": list(r), "QTc (ms)": list(r.values()),
                             "Verdict": ["✓ Eligible" if v <= limit else "✗ Excluded" for v in r.values()]})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        if F.flips(r, limit):
            st.error("The formulas disagree: this person's eligibility depends on the machine.", icon="⚠️")
        else:
            st.success("All formulas agree for this heartbeat.", icon="✅")

    c3, c4 = st.columns(2)
    with c3, st.container(border=True, key="card3"):
        st.markdown(f"<div class='card-title'>Excluded, by heart rate</div>"
                    f"<div class='card-sub'>% of real ECGs over the 450/470 ms limit · {legend_html()}</div>",
                    unsafe_allow_html=True)
        rows = []
        for band, v in borad["by_heart_rate"].items():
            rows += [{"Heart rate": band + " bpm", "Formula": "Bazett", "Excluded %": v["ineligible_bazett_pct"], "ECGs": v["n"]},
                     {"Heart rate": band + " bpm", "Formula": "Fridericia", "Excluded %": v["ineligible_fridericia_pct"], "ECGs": v["n"]}]
        d = pd.DataFrame(rows)
        order = ["<60 bpm", "60-80 bpm", "80-100 bpm", ">100 bpm"]
        bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26).encode(
            x=alt.X("Heart rate:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Formula:N", sort=["Bazett", "Fridericia"]),
            y=alt.Y("Excluded %:Q", title="% excluded"),
            color=alt.Color("Formula:N", scale=alt.Scale(domain=["Bazett", "Fridericia"], range=[BAZ, FRID])),
            tooltip=["Heart rate", "Formula", alt.Tooltip("Excluded %:Q", format=".1f"), alt.Tooltip("ECGs:Q", format=",")])
        labels = bars.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Excluded %:Q", format=".0f"),
                                                            color=alt.value(INK))
        st.altair_chart(base_chart(alt.layer(bars, labels)), use_container_width=True)
        with st.expander("Data table"):
            st.dataframe(d, hide_index=True, use_container_width=True)

    with c4, st.container(border=True, key="card4"):
        st.markdown("<div class='card-title'>Where the two formulas split</div>"
                    "<div class='card-sub'>Each dot is a real ECG from a man (sample of 2,500). "
                    "Orange dots: excluded by Bazett but eligible by Fridericia at 450 ms.</div>",
                    unsafe_allow_html=True)
        men = ecgs[ecgs.sex == "M"].sample(2500, random_state=1).copy()
        men["Result"] = np.where((men.QTcB > 450) & (men.QTcF <= 450), "Bazett only excludes",
                                 np.where((men.QTcB <= 450) & (men.QTcF > 450), "Fridericia only excludes", "Same answer"))
        dom = ["Same answer", "Bazett only excludes", "Fridericia only excludes"]
        pts = alt.Chart(men).mark_circle(size=34, opacity=.75, stroke="#ffffff", strokeWidth=1).encode(
            x=alt.X("QTcF:Q", title="Fridericia QTc (ms)", scale=alt.Scale(domain=[340, 540])),
            y=alt.Y("QTcB:Q", title="Bazett QTc (ms)", scale=alt.Scale(domain=[340, 560])),
            color=alt.Color("Result:N", scale=alt.Scale(domain=dom, range=["#c9d3e3", BAZ, FRID])),
            tooltip=[alt.Tooltip("ecg_id:Q", title="ECG"), "HR", "QT", "QTcB", "QTcF", "Result"])
        rule_x = alt.Chart(pd.DataFrame({"v": [450]})).mark_rule(strokeDash=[4, 4], color=INK2).encode(x="v:Q")
        rule_y = alt.Chart(pd.DataFrame({"v": [450]})).mark_rule(strokeDash=[4, 4], color=INK2).encode(y="v:Q")
        st.altair_chart(base_chart(alt.layer(pts, rule_x, rule_y)), use_container_width=True)
        n_b = int((men.Result == "Bazett only excludes").sum()); n_f = int((men.Result == "Fridericia only excludes").sum())
        st.markdown(f"<span class='small'>In this sample: {n_b} excluded by Bazett only, {n_f} by Fridericia only. "
                    f"Dashed lines: the 450 ms limit.</span>", unsafe_allow_html=True)

    c5, c6 = st.columns([1.3, 1])
    with c5, st.container(border=True, key="card5"):
        st.markdown("<div class='card-title'>Trials whose QTc limit names no formula, by start year</div>"
                    "<div class='card-sub'>Improving, but still about 1 in 3 new trials.</div>", unsafe_allow_html=True)
        yr = pd.DataFrame([{"Start years": k, "Not named %": v["not_named_pct"], "Trials": v["n_with_cutoff"]}
                           for k, v in reg["by_start_year"].items()])
        line = alt.Chart(yr).mark_line(strokeWidth=2, color=FRID, point=alt.OverlayMarkDef(size=80, filled=True, color=FRID)).encode(
            x=alt.X("Start years:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Not named %:Q", title="% of trials", scale=alt.Scale(domain=[0, 100])),
            tooltip=["Start years", alt.Tooltip("Not named %:Q", format=".1f"), alt.Tooltip("Trials:Q", format=",")])
        txt = line.mark_text(dy=-14, fontSize=12).encode(text=alt.Text("Not named %:Q", format=".0f"), color=alt.value(INK))
        st.altair_chart(base_chart(alt.layer(line, txt), 260), use_container_width=True)
        with st.expander("Data table"):
            st.dataframe(yr, hide_index=True, use_container_width=True)

    with c6, st.container(border=True, key="card6"):
        st.markdown("<div class='card-title'>By sponsor type</div>"
                    "<div class='card-sub'>% of trials with a QTc limit and no formula named.</div>", unsafe_allow_html=True)
        names = {"INDUSTRY": "Industry", "OTHER": "Academic / other", "NIH": "NIH", "OTHER_GOV": "Other government"}
        sp = pd.DataFrame([{"Sponsor": names[k], "Not named %": v["not_named_pct"], "Trials": v["n_with_cutoff"]}
                           for k, v in reg["by_sponsor_class"].items()])
        hb = alt.Chart(sp).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=22, color=FRID).encode(
            y=alt.Y("Sponsor:N", sort=sp.sort_values("Not named %", ascending=False).Sponsor.tolist(), title=None),
            x=alt.X("Not named %:Q", title="% of trials", scale=alt.Scale(domain=[0, 100])),
            tooltip=["Sponsor", alt.Tooltip("Not named %:Q", format=".1f"), alt.Tooltip("Trials:Q", format=",")])
        ht = hb.mark_text(align="left", dx=6, fontSize=12).encode(
            text=alt.Text("label:N"), color=alt.value(INK)).transform_calculate(
            label="format(datum['Not named %'], '.0f') + '%  (n=' + format(datum.Trials, ',') + ')'")
        st.altair_chart(base_chart(alt.layer(hb, ht), 260), use_container_width=True)

# ======================= CHECK A TRIAL =======================
with tab_trial:
    with st.container(border=True, key="card7"):
        st.markdown("<div class='card-title'>Check any trial's heart rules</div>"
                    "<div class='card-sub'>Paste a ClinicalTrials.gov ID or the eligibility text. Two independent readers "
                    "(fixed rules and a machine-learning model) mark every QT line; if they disagree, a person should check.</div>",
                    unsafe_allow_html=True)
        examples = reg_rows[reg_rows.label == "not_named"].sort_values("nct")
        ex_ids = ["(type your own)"] + examples.nct.head(6).tolist() + \
                 reg_rows[reg_rows.label == "named"].sort_values("nct").nct.head(2).tolist()
        cc1, cc2 = st.columns([1, 1])
        pick = cc1.selectbox("Example trials", ex_ids)
        nct = cc2.text_input("Trial ID", "" if pick.startswith("(") else pick, placeholder="NCT01234567")
        text = st.text_area("…or paste eligibility criteria", height=110,
                            placeholder="Exclusion criteria:\n* QTc > 470 msec on screening ECG")
        go = st.button("Check trial", type="primary")
    if go:
        criteria, title = text, "Pasted criteria"
        if nct and not text.strip():
            try:
                t = fetch_trial(nct)
                criteria, title = t["criteria"], f"{t['nct']} · {t['title']}"
            except Exception as e:  # network down or unknown ID
                st.warning(f"Could not fetch {nct} live ({type(e).__name__}).")
                criteria = ""
        if not criteria.strip():
            st.info("Nothing to check yet.")
        else:
            out = check(criteria, load_model(), ecgs)
            v = out["verdict"]
            icon = {"none": "ℹ️", "named": "✅", "partly": "⚠️", "unnamed": "⚠️"}[v["status"]]
            with st.container(border=True, key="card8"):
                st.markdown(f"<div class='card-title'>{title}</div>", unsafe_allow_html=True)
                (st.success if v["status"] in ("named", "none") else st.warning)(v["text"], icon=icon)
                show = [x for x in out["lines"] if x["rules"] != "other" or x["ml"] not in (None, "other")]
                nice = {"qtc_named": "Limit, formula named", "qtc_unnamed": "Limit, NO formula", "other": "No limit"}
                if show:
                    st.dataframe(pd.DataFrame([{"Line": x["text"][:220], "Rules": nice[x["rules"]],
                                                "ML model": nice.get(x["ml"], "-"),
                                                "Readers agree": "✓" if x["agree"] else "✗ check"} for x in show]),
                                 hide_index=True, use_container_width=True)
                for x in show:
                    for s in x.get("real_ecg", []):
                        st.markdown(f"• {explain_flip(s)}")

# ======================= SCREENING LOG =======================
with tab_log:
    with st.container(border=True, key="card9"):
        st.markdown("<div class='card-title'>Check a screening log</div>"
                    "<div class='card-sub'>Upload a CSV (columns: id, sex, qt_ms, heart_rate; optional: creatinine, "
                    "creatinine_unit, age, weight_kg) or use the sample. Nothing is stored.</div>", unsafe_allow_html=True)
        up = st.file_uploader("Screening log CSV", type="csv")
        s1, s2 = st.columns(2)
        lim_m = s1.number_input("QTc limit, men (ms)", 400, 520, 450, 5)
        lim_f = s2.number_input("QTc limit, women (ms)", 400, 520, 470, 5)
    if up is not None:
        log = pd.read_csv(up)
        source = "your file"
    else:
        rng = np.random.default_rng(3)
        smp = ecgs.sample(40, random_state=11).reset_index(drop=True)
        log = pd.DataFrame({"id": [f"S-{i+1:02d}" for i in range(40)], "sex": smp.sex, "qt_ms": smp.QT,
                            "heart_rate": smp.HR.round(), "age": smp.age.astype(int),
                            "weight_kg": rng.integers(55, 95, 40),
                            "creatinine": rng.normal(0.95, 0.2, 40).round(2), "creatinine_unit": "mg/dL"})
        log.loc[[4, 17], "creatinine"] = [84.0, 97.0]   # values typed in umol/L but labelled mg/dL
        source = "sample: real PTB-XL QT and heart rate; creatinine, weight and two unit errors are made up"
    try:
        lim = np.where(log.sex.str.upper().str[0] == "M", lim_m, lim_f)
        b = (log.qt_ms / np.sqrt(60 / log.heart_rate)).round()
        f = (log.qt_ms / np.cbrt(60 / log.heart_rate)).round()
        log["QTc Bazett"], log["QTc Fridericia"] = b, f
        log["Bazett"] = np.where(b <= lim, "eligible", "excluded")
        log["Fridericia"] = np.where(f <= lim, "eligible", "excluded")
        log["Formula-sensitive"] = np.where(log.Bazett != log.Fridericia, "⚠️ yes", "")
        if "creatinine" in log:
            unit = log.get("creatinine_unit", "mg/dL").astype(str).str.lower()
            bad = (unit.str.startswith("mg") & (log.creatinine > 15)) | (unit.str.contains("mol") & (log.creatinine < 15))
            log["Unit check"] = np.where(bad, "⚠️ implausible for its unit", "")
        n_flip = int((log["Formula-sensitive"] != "").sum())
        n_unit = int((log.get("Unit check", pd.Series(dtype=str)) != "").sum())
        m = st.columns(3)
        m[0].markdown(kpi("Patients screened", f"{len(log)}", source), unsafe_allow_html=True)
        m[1].markdown(kpi("Formula-sensitive", f"{n_flip}", "verdict changes between Bazett and Fridericia",
                          100 * n_flip / max(len(log), 1)), unsafe_allow_html=True)
        m[2].markdown(kpi("Unit warnings", f"{n_unit}", "creatinine value implausible for the unit written",
                          100 * n_unit / max(len(log), 1)), unsafe_allow_html=True)
        st.write("")
        with st.container(border=True, key="card10"):
            flagged = log[(log["Formula-sensitive"] != "") | (log.get("Unit check", "") != "")]
            st.markdown("<div class='card-title'>Needs a second look</div>", unsafe_allow_html=True)
            st.dataframe(flagged if len(flagged) else log.head(0), hide_index=True, use_container_width=True)
            with st.expander("Full log"):
                st.dataframe(log, hide_index=True, use_container_width=True)
    except Exception as e:
        st.error(f"Could not read the log: {e}. Needed columns: id, sex, qt_ms, heart_rate.")

# ======================= METHOD =======================
with tab_method:
    with st.container(border=True, key="card11"):
        st.markdown(f"""
**Real ECGs.** PTB-XL+ v1.0.1 features from GE's Marquette 12SL algorithm, joined to PTB-XL v1.0.3 age and sex
(PhysioNet, CC BY 4.0; doi 10.13026/g6h6-7g88). {borad['n_ecgs']:,} adult ECGs from {borad['n_patients']:,} people.
QTc recomputed with Bazett, Fridericia, Framingham and Hodges; our Fridericia matches 12SL's own value within 2 ms on
{res['engine_check']['QTcF_vs_12SL']['share_within_2ms']*100:.2f}% of ECGs. Limits 450 ms (men) / 470 ms (women), as in
Borad et al., *Invest New Drugs* 2013. **These are not cancer patients**: the numbers show how much the formula matters, not
how many trial patients were misclassified.

**Trial rules.** {reg['n_trials_pulled']:,} cancer studies from the ClinicalTrials.gov API v2 whose eligibility text mentions
QT (pulled 20 Dec 2026). A trial counts as "not named" if it sets a QT/QTc limit and no formula appears anywhere in its
registry criteria; the full protocol may still name one.

**Readers.** Fixed rules, plus a TF-IDF + logistic-regression model trained on {ev['n_train_lines']:,} lines labelled by
the rules. On {ev['test']['n_lines']} hand-labelled lines from 120 trials held out from training and tuning: rules
{ev['test']['rules']['accuracy']*100:.1f}%, model {ev['test']['ml']['accuracy']*100:.1f}%. Labels were made by the
builders; see data/hand_labels.json.

**Documented harm.** FDA warning letter to Joseph A. Zadra, MD, 14 Oct 2021: an enrolled subject did not meet inclusion
criteria and received study drug after a study coordinator's error converting laboratory values.

**What this is not.** Not a medical device and not advice. It never decides eligibility; it shows where a decision
depends on an unstated choice. Built during GenHacks 2026 with Python, pandas, scikit-learn, Altair and Streamlit;
code written with help from Claude (Anthropic).
""")
