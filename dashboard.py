"""IIoT Anomaly Monitor: a one-page dashboard.

Pick a recording and a detector, press "Start replay", and watch the run play
back second by second as if the sensors were live.

Usage:  streamlit run dashboard.py
"""
import json
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from data import CALIBRATION_ROWS, DEV_GROUPS, EXCLUDED, describe, load_runs
from detectors import SENSORS, IsolationForestDetector, PCAT2QDetector, SigmaRule

st.set_page_config(page_title="IIoT Anomaly Monitor", page_icon="📈", layout="wide")
alt.data_transformers.consolidate_datasets = False   # keep data inside each chart (smooth live redraws)

SETTINGS = Path("results/chosen_settings.json")
chosen = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {
    "sigma rule": 6, "Isolation Forest": 0.95, "PCA T²+Q": 3}
DETECTORS = {
    "PCA T²+Q (recommended)": lambda: PCAT2QDetector(chosen["PCA T²+Q"]),
    "Isolation Forest": lambda: IsolationForestDetector(chosen["Isolation Forest"]),
    f"{chosen['sigma rule']:g}-sigma": lambda: SigmaRule(chosen["sigma rule"]),
    "3-sigma": lambda: SigmaRule(3),
}
NAMES = {"Accelerometer1RMS": "Vibration 1", "Accelerometer2RMS": "Vibration 2", "Current": "Motor current",
         "Pressure": "Pressure", "Temperature": "Motor temperature", "Thermocouple": "Fluid temperature",
         "Voltage": "Motor voltage", "Volume Flow RateRMS": "Flow rate"}


@st.cache_data
def get_runs():
    return {k: v for k, v in load_runs().items() if k not in EXCLUDED}


@st.cache_data
def run_detector(run_name, detector_name):
    """Fit on the first 400 s and score the whole run (only looks backwards in time)."""
    df = get_runs()[run_name]
    det = DETECTORS[detector_name]().fit(df.iloc[:CALIBRATION_ROWS])
    out = df[SENSORS].rename(columns=NAMES).reset_index(drop=True)
    out["second"] = range(len(df))
    out["score"] = det.score(df)
    out["alert"] = det.predict(df)
    out["fault"] = df["anomaly"].to_numpy().astype(int)
    out.loc[: CALIBRATION_ROWS - 1, "alert"] = 0     # no alerts while calibrating
    return out


def score_chart(view, total):
    base = alt.Chart(view).encode(x=alt.X("second:Q", title="Seconds", scale=alt.Scale(domain=[0, total])))
    fault = base.mark_rect(color="#f6caca", opacity=0.6).encode(x2="second_end:Q").transform_filter("datum.fault == 1")
    alerts = base.mark_rect(color="#c0392b").encode(x2="second_end:Q", y=alt.value(0), y2=alt.value(12)) \
        .transform_filter("datum.alert == 1")
    line = base.mark_line(color="#2f6db3", strokeWidth=1.4).encode(
        y=alt.Y("score:Q", title="Score (1 = threshold)", scale=alt.Scale(type="log")))
    rule = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(strokeDash=[5, 4], color="black").encode(y="y:Q")
    return (fault + line + rule + alerts).properties(height=260).to_dict()


def sensor_chart(view, sensors, total):
    """One small chart per sensor, each with its own y-axis."""
    long = view.melt(id_vars="second", value_vars=sensors, var_name="sensor", value_name="value")
    return alt.Chart(long).mark_line(strokeWidth=1.2, color="#5b6b82").encode(
        x=alt.X("second:Q", title="Seconds", scale=alt.Scale(domain=[0, total])),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
    ).properties(height=90, width=900).facet(
        row=alt.Row("sensor:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left"))
    ).resolve_scale(y="independent").to_dict()


# ---------------------------------------------------------------- sidebar
runs = get_runs()
with st.sidebar:
    st.header("IIoT Anomaly Monitor")
    st.caption("SKAB water-pump testbed · 8 sensors at 1 Hz")
    test_runs = [k for k in runs if k.split("/")[0] not in DEV_GROUPS]
    run_name = st.selectbox("Recording (TEST runs first)", test_runs + [k for k in runs if k not in test_runs],
                            format_func=lambda k: f"{k} · {describe(k)}")
    detector_name = st.selectbox("Detector", list(DETECTORS))
    speed = st.select_slider("Replay speed", options=[10, 25, 50, 100], value=50, format_func=lambda v: f"{v}×")
    sensors = st.multiselect("Sensors to show", list(NAMES.values()),
                             default=["Motor temperature", "Fluid temperature", "Flow rate"], max_selections=4)
    start = st.button("▶ Start replay", type="primary", use_container_width=True)
    show_all = st.button("Show whole run", use_container_width=True)

# ---------------------------------------------------------------- main page
st.title("Real-time anomaly detection for an industrial pump")
st.write(f"**{run_name}** — {describe(run_name)}. The detector learns normal behaviour from the first "
         f"{CALIBRATION_ROWS} seconds, then scores every new reading. The red band shows the real fault "
         "(never used by the detector); the dark red bar shows alerts.")

data = run_detector(run_name, detector_name)
data["second_end"] = data["second"] + 1
total = len(data)

kpi = st.columns(4)
kpi_slots = [c.empty() for c in kpi]
chart_slot = st.empty()
sensor_slot = st.empty()


def draw(t):
    view = data.iloc[:t]
    last = view.iloc[-1]
    in_alert = int(view["alert"].sum())
    status = "🔴 ALERT" if last["alert"] else ("⏳ Calibrating" if t <= CALIBRATION_ROWS else "🟢 Normal")
    kpi_slots[0].metric("Time in run", f"{t} / {total} s")
    kpi_slots[1].metric("Score ÷ threshold", f"{last['score']:.2f}")
    kpi_slots[2].metric("Status", status)
    kpi_slots[3].metric("Seconds in alert", f"{in_alert}")
    chart_slot.vega_lite_chart(score_chart(view, total), use_container_width=True)
    if sensors:
        sensor_slot.vega_lite_chart(sensor_chart(view, sensors, total))


if start:
    step = speed // 2                       # redraw twice per second
    for t in range(CALIBRATION_ROWS, total + step, step):
        draw(min(t, total))
        time.sleep(0.5)
elif show_all:
    draw(total)
else:
    draw(CALIBRATION_ROWS)

# ---------------------------------------------------------------- results
st.divider()
st.subheader("How the detectors compare on the 17 TEST runs")
results_file = Path("results/test_results.csv")
if results_file.exists():
    res = pd.read_csv(results_file)
    table = pd.DataFrame({
        "Detector": res["detector"],
        "Precision": res["precision"].round(2),
        "Recall": res["recall"].round(2),
        "F1": res["f1"].round(2),
        "False alarm rate": (res["false_alarm_rate"] * 100).round(1).astype(str) + "%",
        "Faults detected": res["faults_detected"],
        "Median delay (s)": res["median_delay_s"],
    })
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Business rule: at most 20% false alarms on normal data. PCA T²+Q is the best detector "
               "that stays (almost) within this limit.")
else:
    st.info("Run `python run.py` to create the results table.")
