# 🫀 Same Heartbeat

**One heartbeat, two formulas, two answers about who gets into a cancer trial.**

**Live app: https://same-heartbeat.streamlit.app/** · [51-second walkthrough](screenshots/app-walkthrough.mp4)

Before a cancer trial, an ECG decides who may take part: the corrected QT interval (QTc) must be under a limit such as
450 ms. But QTc can be calculated with several formulas, and they disagree. Many trial rules set the limit without
saying which formula to use, so the same patient can be eligible at one site and excluded at another.

Same Heartbeat measures how big that gap is, on real data, and gives trial teams tools to catch it.

## What we found (all reproducible from this repository)

| Finding | Number | Data |
|---|---|---|
| Real ECGs whose eligibility flips between Bazett and Fridericia (450/470 ms limits) | **10.6%** (2,293 of 21,666) | PhysioNet PTB-XL+ |
| …at heart rates above 100 bpm | **35.6%** | PhysioNet PTB-XL+ |
| Cancer trials with a QTc limit that name no formula | **43.4%** (4,258 of 9,809) | ClinicalTrials.gov, pulled 20 Dec 2026 |
| …among trials started 2023-2026 | 31.7% | ClinicalTrials.gov |
| Accuracy reading trial rules (held-out lines, labelled separately by an AI assistant) | 99.4% rules · 99.4% ML model (169 lines) | this repository |

PTB-XL patients are not cancer patients: these numbers show how much the formula matters, not how many trial patients
were misclassified. A registry entry may omit the formula even when the full protocol names it.

## The app

- **Overview:** a real ECG (PTB-XL #248) that is excluded by Bazett (461 ms) and eligible by Fridericia (426 ms),
  a QTc calculator, and charts of the findings.
- **Check a trial:** enter any ClinicalTrials.gov ID (fetched live) or paste eligibility text. Fixed rules and a
  machine-learning model each read every QT line; disagreements are sent to a person.
- **Check a screening log:** upload a CSV; flags patients whose heart verdict depends on Bazett vs Fridericia, whose
  kidney verdict depends on Cockcroft-Gault vs CKD-EPI 2021 at the trial's limit, and creatinine values implausible for
  their unit (the kind of conversion error in FDA's 2021 warning letter to Dr Joseph A. Zadra). Each flag comes with a
  plain-language reason.

## Safety and privacy

- Uploaded files are processed in memory for the visitor's session and never written to disk (5 MB, 5,000 rows max).
- Every piece of outside text (trial titles and criteria, file names) is HTML-escaped before display; tests cover this.
- Inputs are validated (column names, sex, QT 200-800 ms, heart rate 20-250 bpm); bad rows are set aside with a reason.
- Trial lookups use the public ClinicalTrials.gov API, cached for 6 hours, with clear messages for unknown IDs and outages.
- Streamlit usage statistics are off; error details are hidden from visitors.
- Every chart carries a screen-reader description and a data table.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (formula engine, rule reader, screening-log validation, and the app itself run headless):

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Reproduce the numbers

The app ships with small pre-computed files in `app_data/`. To rebuild them from the original sources:

```bash
# 1. Real ECGs: download into data/raw/ (PhysioNet, CC BY 4.0)
#    https://physionet.org/files/ptb-xl-plus/1.0.1/features/12sl_features.csv
#    https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv
python -m sameheartbeat.ptbxl                 # -> data/ptbxl_results.json

# 2. Trial rules from the ClinicalTrials.gov API v2
python -m sameheartbeat.registry --fetch      # -> data/registry_summary.json

# 3. Line classifier, scored on data/hand_labels.json
python -m sameheartbeat.lines
python -m sameheartbeat.classifier            # -> data/classifier_eval.json

# 4. Pack the app's files
python -m sameheartbeat.build_app_data
```

Registry results change as ClinicalTrials.gov is updated.

## How it works

- `sameheartbeat/formulas.py`: Bazett, Fridericia, Framingham, Hodges QTc; Cockcroft-Gault and CKD-EPI 2021.
  Checked against GE 12SL's own QTc values: Fridericia within 2 ms on 99.99% of ECGs.
- `sameheartbeat/registry.py`: finds QT/QTc limits in eligibility text (handles "msecs", "0.47 seconds", missing
  units, and misspellings such as "Fredericia", "Frediricia", "Bazzett").
- `sameheartbeat/classifier.py`: character and word n-gram TF-IDF + logistic regression, trained on 13,755 lines.
  Rules were tuned on a separate dev set (`data/hand_labels.json` → `dev`); the `test` set comes from 120 trials never
  looked at while tuning. Labels were assigned line by line by an AI assistant (Claude), not by clinical
  experts; spot-checks are welcome.
- `sameheartbeat/checker.py`, `sameheartbeat/screening.py`: the trial and screening-log checks, with input validation.

## Data and licences

- PTB-XL+ v1.0.1 (doi:10.13026/g6h6-7g88) and PTB-XL v1.0.3, PhysioNet, CC BY 4.0. Strodthoff et al. 2023;
  Wagner et al. 2020.
- ClinicalTrials.gov API v2, U.S. National Library of Medicine.
- Borad MJ et al., *Invest New Drugs* 2013;31:1056-65: QTc formula choice changed phase I ineligibility from 3.1% to 17.7%.

## Limits

Not a medical device and not medical advice. It never decides eligibility; it shows where a decision depends on an
unstated choice.

## Built with

Python, pandas, NumPy, scikit-learn, Altair, Streamlit. Built during GenHacks 2026; code written with help from Claude
(Anthropic).
