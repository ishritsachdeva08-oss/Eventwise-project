"""Reference check: run the exported model on the quantities a school actually arranged for ONE real Annual Day.

Usage: python src/compare_with_real.py            (needs data/real_annual_day_case.csv, which is NOT uploaded to GitHub)
Writes the comparison into outputs/results_summary.json under "real_case" so the report builds from it.
One event cannot measure accuracy; it only shows whether the estimates are in a realistic range.
"""
import json, math, sys
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent.parent
case_file = root / "data" / "real_annual_day_case.csv"
if not case_file.exists():
    sys.exit("data/real_annual_day_case.csv not found - nothing to compare.")
M = json.loads((root / "outputs" / "model_export.json").read_text())
case = pd.read_csv(case_file)
att = float(case.loc[case.item == "expected_attendance", "quantity_low"].iloc[0])
DUR = float(case.loc[case.item == "duration_hours", "quantity_low"].iloc[0])   # real programme length

def fv(f, p):
    if f.startswith("att_x_season_"): return p["att"] if p["season"] == f[13:] else 0
    if f.startswith("season_"): return 1 if p["season"] == f[7:] else 0
    if f == "expected_attendance": return p["att"]
    if f == "duration_hours": return p["dur"]
    if f == "recurring_annually": return 1
    if f == "is_long_event": return int(p["dur"] >= 4)
    if f.startswith("event_type_"): return int(p["type"] == f[11:])
    if f.startswith("attdur_x_"): return p["att"] * p["dur"] * int(p["type"] == f[9:])
    if f.startswith("att_x_"): return p["att"] * int(p["type"] == f[6:])
    return 0

def predict(resource, dur, season):
    R = M["resources"][resource]; p = {"att": att, "dur": dur, "season": season, "type": "Annual Day"}
    return max(0.0, R["linear"]["intercept"] + sum(R["linear"]["coef"][f] * fv(f, p) for f in M["features"]))

MODEL = {"chairs": "Chairs", "tables": "Tables", "water_bottles": "Water bottles"}
INDEPENDENT = {"chairs": "yes", "tables": "no (set to match)", "water_bottles": "no (set to match)"}
rows = []
for _, r in case[~case.item.isin(["expected_attendance", "duration_hours"])].iterrows():
    season = "Winter" if r.season == "all" else r.season
    est = {d: predict(MODEL[r["item"]], d, season) for d in (DUR - 0.5, DUR, DUR + 0.5)}
    used = f"{int(r.quantity_low)}" if r.quantity_low == r.quantity_high else f"{int(r.quantity_low)}-{int(r.quantity_high)}"
    mid = (r.quantity_low + r.quantity_high) / 2
    rows.append({"item": f"{MODEL[r['item']]}" + ("" if r.season == "all" else f" ({r.season})"), "used": used, "unit": r.unit,
                 "model": round(est[DUR]), "range": f"{round(est[DUR - 0.5])}-{round(est[DUR + 0.5])}",
                 "diff_pct": round(100 * (est[DUR] - mid) / mid, 1), "independent": INDEPENDENT[r["item"]]})
out = root / "outputs" / "results_summary.json"
S = json.loads(out.read_text()); S["real_case"] = {"attendance": int(att), "duration_h": DUR, "rows": rows}
out.write_text(json.dumps(S, indent=1))
ch = next(r for r in rows if r["item"] == "Chairs")
M["real_check"] = {"event": "Annual Day", "attendance": int(att), "duration_h": DUR, "chairs_arranged": int(ch["used"]), "chairs_estimate": ch["model"]}
(root / "outputs" / "model_export.json").write_text(json.dumps(M))
print(pd.DataFrame(rows).to_string(index=False))
