"""Pack the small files the web app ships with (no raw downloads needed at runtime)."""

from __future__ import annotations

import json
from pathlib import Path

from . import ptbxl, registry

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "app_data"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = ptbxl.add_qtc(ptbxl.adults(ptbxl.load()))
    keep = df[["ecg_id", "sex", "age", "QT_Int_Global", "RR_Mean_Global", "HR",
               "QTcB", "QTcF", "QTcFram", "QTcH"]].rename(
        columns={"QT_Int_Global": "QT", "RR_Mean_Global": "RR_ms"})
    keep["HR"] = keep["HR"].round(1)
    keep["age"] = keep["age"].where(keep["age"] < 300, 90)  # PTB-XL stores >89 as 300
    keep.to_csv(OUT / "ptbxl_qtc.csv.gz", index=False, compression="gzip")

    rows = registry.rows()
    compact = [{"nct": r["nct"], "title": r["title"][:160], "year": r["start"][:4],
                "sponsor_class": r["sponsor_class"], "label": r["label"],
                "evidence": (r["evidence"] or [""])[0][:300]} for r in rows]
    (OUT / "registry.json").write_text(json.dumps(compact))
    for name in ("ptbxl_results.json", "registry_summary.json", "classifier_eval.json"):
        (OUT / name).write_text((ROOT / "data" / name).read_text())
    (OUT / "qt_line_model.pkl").write_bytes((ROOT / "data" / "qt_line_model.pkl").read_bytes())
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
