"""EventWise - Streamlit app (same model and rules as the website in web/template.html).

Runs the exported model (outputs/model_export.json) with plain Python, so only
`streamlit` and `pandas` are needed on Streamlit Community Cloud.
Training data is SYNTHETIC (checked against one real Annual Day) - the estimate is advisory and a human organiser must review it.
"""
import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_FILE = Path(__file__).resolve().parent / "outputs" / "model_export.json"


@st.cache_data
def load_model():
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


# ---------- model logic (mirrors the JavaScript on the website) ----------
def feature_value(f, p):
    if f.startswith("att_x_season_"):
        return p["att"] if p["season"] == f[len("att_x_season_"):] else 0
    if f.startswith("season_"):
        return 1 if p["season"] == f[len("season_"):] else 0
    if f == "expected_attendance":
        return p["att"]
    if f == "duration_hours":
        return p["dur"]
    if f == "recurring_annually":
        return 1 if p["rec"] else 0
    if f == "is_long_event":
        return 1 if p["dur"] >= 4 else 0
    if f.startswith("event_type_"):
        return 1 if p["type"] == f[len("event_type_"):] else 0
    if f.startswith("attdur_x_"):
        return p["att"] * p["dur"] if p["type"] == f[len("attdur_x_"):] else 0
    if f.startswith("att_x_"):
        return p["att"] if p["type"] == f[len("att_x_"):] else 0
    return 0


def predict_linear(m, resource, x):
    lin = m["resources"][resource]["linear"]
    return lin["intercept"] + sum(lin["coef"][f] * x[f] for f in m["features"])


def predict_tree(m, resource, x):
    t = m["resources"][resource]["tree"]
    i = 0
    while t["left"][i] != -1:
        feat = m["features"][t["feature"][i]]
        i = t["left"][i] if x[feat] <= t["threshold"][i] else t["right"][i]
    return t["value"][i]


def validate(m, p):
    if not all(math.isfinite(v) for v in (p["att"], p["dur"], p["buf"])):
        return "Enter numbers in attendance, duration and buffer."
    if p["att"] <= 0:
        return "Expected attendance must be greater than 0."
    if p["att"] != int(p["att"]):
        return "Expected attendance must be a whole number of people."
    if not 0.5 <= p["dur"] <= 12:
        return "Duration must be between 0.5 and 12 hours."
    if not 0 <= p["buf"] <= 50:
        return "Safety buffer must be between 0 and 50 percent."
    if p["type"] not in m["event_types"]:
        return "Choose an event type from the list."
    if p.get("season") not in m["seasons"]:
        return "Choose a season from the list."
    return ""


def estimate_one(m, p, name):
    R = m["resources"][name]
    x = {f: feature_value(f, p) for f in m["features"]}
    lin = max(0.0, predict_linear(m, name, x))
    tre = max(0.0, predict_tree(m, name, x))
    final = math.ceil(lin * (1 + p["buf"] / 100))
    warns = []
    a0, a1 = m["train_range"]["expected_attendance"]
    d0, d1 = m["train_range"]["duration_hours"]
    if not a0 <= p["att"] <= a1:
        warns.append(f"Attendance is outside the training range ({a0}-{a1}). This is extrapolation; be extra cautious.")
    if not d0 <= p["dur"] <= d1:
        warns.append(f"Duration is outside the training range ({d0}-{d1} hours).")
    if R["rmse"] > 0.3 * final:
        warns.append(f"The typical error for {name.lower()} is large compared with this estimate, "
                     "so treat it as a rough guide and check it by hand.")
    return {"name": name, "lin": lin, "tre": tre, "final": final, "warns": warns,
            "rmse": R["rmse"], "unit": R["unit"], "per": R["per_square"], "lpu": R.get("litres_per_unit")}


# ---------- page ----------
def main():
    st.set_page_config(page_title="EventWise", page_icon="🪑", layout="wide")
    m = load_model()
    if "seasons" not in m or any("uses_season" not in r for r in m["resources"].values()):
        st.error("The model file outputs/model_export.json in this repository is out of date. "
                 "Upload the latest outputs/model_export.json together with streamlit_app.py and reboot the app.")
        st.stop()

    st.title("EventWise")
    st.write("Estimate how many chairs and other reusable supplies to arrange for a school event, "
             "using only what is known before the event.")

    left, right = st.columns([1, 2], gap="large")

    with left:
        st.subheader("Event details")
        # outside the form, so the buffer label and the score table follow the choice immediately
        group = st.selectbox("Resource to estimate", list(m["groups"].keys()))
        what = {"Chairs": "chairs", "Water requirement": "water", "Tables": "tables"}.get(group, group.lower())
        with st.form("estimate_form"):
            etype = st.selectbox("Event type", m["event_types"])
            uses_season = any(m["resources"][n]["uses_season"] for n in m["groups"][group])
            if uses_season:
                season = st.selectbox("Season (water need is higher in summer)", m["seasons"],
                                      index=m["seasons"].index("Winter"))
            else:
                season = "Winter"          # not used by chairs / tables
            att = st.number_input("Expected attendance (people)", min_value=1, value=450, step=1)
            dur = st.number_input("Duration (hours, 0.5-12)", min_value=0.5, max_value=12.0, value=3.0, step=0.5)
            rec = st.checkbox("Held every year", value=True)
            buf = st.number_input(f"Safety buffer (% extra {what}, 0-50)", min_value=0.0, max_value=50.0,
                                  value=5.0, step=1.0)
            go = st.form_submit_button("Estimate")

    with right:
        st.subheader(f"Estimate: {group}")
        if not go:
            st.info(f"Enter the event details and press Estimate to see the {group.lower()} estimate.")
        else:
            p = {"res": group, "type": etype, "att": float(att), "dur": float(dur), "rec": rec, "buf": float(buf), "season": season}
            err = validate(m, p)
            if err:
                st.error(err)
            else:
                all_warns = []
                many = len(m["groups"][group]) > 1
                if many:
                    st.info("**Either / or:** these are two ways to supply the same water. "
                            "Arrange the containers **or** the bottles, not both.")
                for i, name in enumerate(m["groups"][group]):
                    r = estimate_one(m, p, name)
                    st.markdown(f"**{'Option ' + 'AB'[i] + ' – ' if many else ''}{name}**")
                    st.metric(label=r["unit"], value=f"{r['final']:,}")
                    squares = min(150, max(1, round(r["final"] / r["per"])))
                    st.markdown(f"<span style='color:#2c6b5a;letter-spacing:2px;line-height:1.3'>{'■' * squares}</span>",
                                unsafe_allow_html=True)
                    st.caption(f"Each square = {r['per']} {r['unit'].split(' (')[0]}"
                               + (" (display capped)." if r["final"] / r["per"] > 150 else "."))
                    lo, hi = max(0, round(r["lin"] - r["rmse"])), round(r["lin"] + r["rmse"])
                    st.write(
                        f"- **Method:** Machine-learning model: {m['final_model']}\n"
                        f"- **Raw model estimate:** {r['lin']:.1f} {r['unit']}\n"
                        f"- **Safety buffer:** {p['buf']:g}% → {r['lin']:.1f} × {1 + p['buf'] / 100:.2f} = "
                        f"{r['lin'] * (1 + p['buf'] / 100):.1f}, rounded up to {r['final']}\n"
                        + (f"- **Total water:** about {round(r['final'] * r['lpu'])} litres ({p['season']})\n" if r["lpu"] else "")
                        + f"- **Typical error:** about ±{r['rmse']:.{1 if r['rmse'] < 10 else 0}f} {r['unit']} on test data "
                        f"(rough range {lo}–{hi} before buffer)\n"
                        f"- **Decision tree says:** {r['tre']:.0f} {r['unit']} (comparison only)")
                    all_warns += r["warns"]
                for w in dict.fromkeys(all_warns):
                    st.warning(w)

    st.subheader(f"How well did the models do? ({group.lower()})")
    st.caption(f"Scores on {m['n_test']} unseen test events (synthetic data). MAE and RMSE are in the unit "
               "shown for each resource; lower is better.")
    rc = m.get("real_check")
    if rc:
        st.caption(f"Reality check: the models learn from synthetic data. For one real {rc['event']} "
                   f"({rc['attendance']} expected visitors, {rc['duration_h']:g} h programme) EventWise estimated "
                   f"{rc['chairs_estimate']} chairs and the school arranged {rc['chairs_arranged']}. One event cannot "
                   "measure the typical error, so keep checking estimates by hand.")
    for name in m["groups"][group]:
        R = m["resources"][name]
        st.markdown(f"**{name}** – measured in {R['unit']}")
        df = pd.DataFrame(R["metrics"]).T[["MAE", "RMSE", "R2"]].rename(columns={"R2": "R²"})
        st.dataframe(df.style.format("{:.3f}", subset=["R²"]).format("{:.1f}", subset=["MAE", "RMSE"]))

    st.caption("Method: Linear Regression (primary) with a Decision Tree shown for comparison. "
               "The models are trained on synthetic data and checked against one real Annual Day, so scores do not prove accuracy at a real school. "
               "Correlation in the data is not proof that one factor causes another. "
               "A human organiser must review every estimate.")


if __name__ == "__main__":
    main()
