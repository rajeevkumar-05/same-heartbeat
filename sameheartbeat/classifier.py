"""A small machine-learning model that reads one eligibility line about QT and says
whether it sets a QTc limit, and whether it names the correction formula.

Trained on ~14,000 real ClinicalTrials.gov lines labelled by the fixed rules
(weak supervision), with character n-grams so it copes with misspellings and
missing units. Scored against 166 hand-labelled lines from 120 held-out trials
that were never used for training.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, Pipeline

from .lines import rule_label

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL = DATA / "qt_line_model.pkl"
LABELS = ["qtc_named", "qtc_unnamed", "other"]


def make_model() -> Pipeline:
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
                                 min_df=3, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                                 min_df=2, sublinear_tf=True, token_pattern=r"[A-Za-z]+|\d+")),
    ])
    return Pipeline([("feats", feats),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])


def train() -> dict:
    rows = json.loads((DATA / "qt_lines.json").read_text())
    train_rows = [r for r in rows if r["split"] == "train"]
    model = make_model().fit([r["text"] for r in train_rows], [r["rule"] for r in train_rows])
    MODEL.write_bytes(pickle.dumps(model))

    hand_all = json.loads((DATA / "hand_labels.json").read_text())

    def score(gold, pred):
        rep = classification_report(gold, pred, labels=LABELS, output_dict=True, zero_division=0)
        return {"accuracy": round(rep["accuracy"], 3),
                "per_class_f1": {k: round(rep[k]["f1-score"], 3) for k in LABELS},
                "confusion(rows=gold)": confusion_matrix(gold, pred, labels=LABELS).tolist()}

    result = {"n_train_lines": len(train_rows),
              "note": "dev = hand-labelled set the rules were tuned on (optimistic); "
                      "test = fresh held-out trials, never seen while tuning (headline)."}
    for split in ("dev", "test"):
        hand = hand_all[split]
        texts = [h["text"] for h in hand]
        gold = [h["hand"] for h in hand]
        ml = list(model.predict(texts))
        rules = [rule_label(t) for t in texts]
        result[split] = {"n_lines": len(hand), "rules": score(gold, rules), "ml": score(gold, ml),
                         "disagreements": [{"text": t[:200], "hand": g, "rules": r, "ml": m}
                                           for t, g, r, m in zip(texts, gold, rules, ml)
                                           if g != r or g != m]}
    (DATA / "classifier_eval.json").write_text(json.dumps(result, indent=1))
    return result


def load_model() -> Pipeline:
    return pickle.loads(MODEL.read_bytes())


if __name__ == "__main__":
    r = train()
    for split in ("dev", "test"):
        x = r[split]
        print(split, "n=", x["n_lines"], "| rules acc", x["rules"]["accuracy"], x["rules"]["per_class_f1"],
              "| ml acc", x["ml"]["accuracy"], x["ml"]["per_class_f1"])
    for d in r["test"]["disagreements"]:
        print(f"- hand={d['hand']:11} rules={d['rules']:11} ml={d['ml']:11} | {d['text'][:140]}")
