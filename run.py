"""Run the whole experiment in one go:

    1. load the SKAB runs and split them into DEV (tuning) and TEST
    2. tune each detector's alert threshold on DEV
    3. evaluate every detector on the TEST runs
    4. error analysis by fault type
    5. long healthy run: how many false alarms over 2.5 hours?
    6. simple business case
    7. save tables to results/ and figures to figures/, and add one line
       to results/runs_log.csv so every run of the experiment is recorded

Usage:  python run.py
"""
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from data import (CALIBRATION_ROWS, DEV_GROUPS, EXCLUDED, MAX_FALSE_ALARM_RATE,  # noqa: E402
                  describe, load_healthy_run, load_runs, validate)
from detectors import (AlwaysAlarm, IsolationForestDetector, PCAT2QDetector,  # noqa: E402
                       SigmaRule, smooth_alerts)

pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- metrics
def counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.array([((y_true == 1) & (y_pred == 1)).sum(), ((y_true == 0) & (y_pred == 1)).sum(),
                     ((y_true == 1) & (y_pred == 0)).sum(), ((y_true == 0) & (y_pred == 0)).sum()])


def scores(c):
    """Precision, recall, F1 and false alarm rate from summed [tp, fp, fn, tn]."""
    tp, fp, fn, tn = c
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "false_alarm_rate": far}


def delay(y_true, y_pred):
    """Seconds from fault start to the first alert (None if never detected)."""
    start = int(np.argmax(y_true == 1))
    hits = np.flatnonzero(y_pred[start:] == 1)
    return int(hits[0]) if hits.size else None


def evaluate(detector, runs):
    """Fit on each run's first 400 s, predict the rest. Returns one row per run."""
    rows = []
    for name, df in runs.items():
        det = detector.fit(df.iloc[:CALIBRATION_ROWS])
        y = df["anomaly"].to_numpy()[CALIBRATION_ROWS:].astype(int)
        p = det.predict(df)[CALIBRATION_ROWS:]
        rows.append({"run": name, "y": y, "pred": p, "score": det.score(df)[CALIBRATION_ROWS:],
                     "counts": counts(y, p), "delay": delay(y, p)})
    return rows


def summary(name, rows):
    total = sum(r["counts"] for r in rows)
    delays = [r["delay"] for r in rows if r["delay"] is not None]
    return {"detector": name, **scores(total), "faults_detected": f"{len(delays)}/{len(rows)}",
            "median_delay_s": np.median(delays) if delays else None}


# ---------------------------------------------------------------- 1. data
runs = load_runs()   # every run is checked by data.validate() while loading
healthy = load_healthy_run()
checks = [{"run": name, "rows": len(df), "faulty_rows": int(df["anomaly"].sum()),
           "problems": "; ".join(validate(df)) or "OK"} for name, df in runs.items()]
checks.append({"run": "anomaly-free", "rows": len(healthy), "faulty_rows": 0,
               "problems": "; ".join(validate(healthy, labelled=False)) or "OK"})
checks = pd.DataFrame(checks)
print(f"Data check: {(checks.problems == 'OK').sum()} of {len(checks)} files passed")
dev = {k: v for k, v in runs.items() if k.split("/")[0] in DEV_GROUPS and k not in EXCLUDED}
test = {k: v for k, v in runs.items() if k.split("/")[0] not in DEV_GROUPS and k not in EXCLUDED}
print(f"Loaded {len(runs)} runs: {len(dev)} DEV (tuning), {len(test)} TEST, excluded {EXCLUDED}\n")

# ---------------------------------------------------------------- 2. tuning on DEV
# Try several threshold multipliers ("scale") and keep the best F1 whose
# false alarm rate on DEV is at most 20%. TEST runs are not used here.
GRIDS = {
    "sigma rule": (SigmaRule, [3, 4.5, 6, 7.5, 9, 12, 15, 18]),
    "Isolation Forest": (IsolationForestDetector, [0.9, 0.95, 1.0, 1.05, 1.1]),
    "PCA T²+Q": (PCAT2QDetector, [1, 1.5, 2, 3, 4, 6, 8, 12, 16]),
}
tuning, chosen = [], {}
for family, (Detector, grid) in GRIDS.items():
    for scale in grid:
        s = summary(family, evaluate(Detector(scale), dev))
        tuning.append({**s, "scale": scale})
    ok = [t for t in tuning if t["detector"] == family and t["false_alarm_rate"] <= MAX_FALSE_ALARM_RATE]
    chosen[family] = max(ok, key=lambda t: t["f1"])["scale"]
tuning = pd.DataFrame(tuning)
print("Tuning on DEV (chosen scale per detector):", chosen, "\n")

# ---------------------------------------------------------------- 3. TEST evaluation
detectors = [AlwaysAlarm(), SigmaRule(3), SigmaRule(chosen["sigma rule"]),
             IsolationForestDetector(chosen["Isolation Forest"]), PCAT2QDetector(chosen["PCA T²+Q"])]
rng = np.random.default_rng(0)
results, test_rows, all_rows = [], {}, {}
for det in detectors:
    rows = evaluate(det, test)
    test_rows[det.name] = rows
    all_rows[det.name] = evaluate(det, {**dev, **test})
    s = summary(det.name, rows)
    if isinstance(det, AlwaysAlarm):
        s["median_delay_s"] = None   # alarming all the time says nothing about delay
    # 95% bootstrap interval for F1: resample the test runs 2,000 times.
    c = np.array([r["counts"] for r in rows])
    boot = [scores(c[rng.integers(0, len(c), len(c))].sum(axis=0))["f1"] for _ in range(2000)]
    s["f1_ci_low"], s["f1_ci_high"] = np.percentile(boot, [2.5, 97.5])
    if not isinstance(det, AlwaysAlarm):   # ROC AUC: how well the score ranks faulty above normal seconds
        s["auc"] = roc_auc_score(np.concatenate([r["y"] for r in rows]), np.concatenate([r["score"] for r in rows]))
    results.append(s)
results = pd.DataFrame(results)
print("TEST results\n", results.round(3).to_string(index=False), "\n")

# ---------------------------------------------------------------- 4. error analysis (PCA)
def family(run_name):
    d = describe(run_name).lower()
    for word, fam in [("inlet", "valve (inlet)"), ("outlet", "valve (outlet)"), ("leak", "leak"),
                      ("rotor", "rotor imbalance"), ("water in", "water level"),
                      ("cavitation", "cavitation"), ("hot water", "hot water")]:
        if word in d:
            return fam


best = detectors[-1].name
by_family = []
for fam in ["valve (inlet)", "valve (outlet)", "leak", "rotor imbalance", "water level", "cavitation", "hot water"]:
    rows = [r for r in all_rows[best] if family(r["run"]) == fam]
    by_family.append({"fault_type": fam, **summary(best, rows)})
by_family = pd.DataFrame(by_family).drop(columns=["detector", "median_delay_s"])
before = after = np.zeros(2)
for r in all_rows[best]:
    idx = np.flatnonzero(r["y"])
    normal = r["y"] == 0
    for seg, sel in [("before", np.arange(len(r["y"])) < idx[0]), ("after", np.arange(len(r["y"])) > idx[-1])]:
        add = np.array([(sel & normal & (r["pred"] == 1)).sum(), (sel & normal).sum()])
        before, after = (before + add, after) if seg == "before" else (before, after + add)
print(f"Error analysis for {best} (all runs)\n", by_family.round(2).to_string(index=False))
print(f"False alarm rate before the fault {before[0] / before[1]:.0%}, after the fault {after[0] / after[1]:.0%}")
print("Missed faults on TEST:", [r["run"] for r in test_rows[best] if r["delay"] is None], "\n")

# ---------------------------------------------------------------- 5. long healthy run


def healthy_alarm_share(det, recalibrate_every=0, lag=600):
    """Share of seconds in alert on the 2.5 h fault-free run. Optionally refit
    every `recalibrate_every` s on the 400 s window ending `lag` s earlier."""
    n, t = len(healthy), CALIBRATION_ROWS
    score = np.zeros(n)
    det.fit(healthy.iloc[:CALIBRATION_ROWS])
    while t < n:
        end = min(n, t + recalibrate_every) if recalibrate_every else n
        score[t:end] = det.score(healthy.iloc[:end])[t:end]
        t = end
        if recalibrate_every and t - lag - CALIBRATION_ROWS >= 0:
            det.fit(healthy.iloc[t - lag - CALIBRATION_ROWS:t - lag])
    flags = score > 1
    alerts = flags if isinstance(det, SigmaRule) else smooth_alerts(flags)
    alerts = alerts[CALIBRATION_ROWS:].astype(int)
    episodes = int((np.diff(np.concatenate([[0], alerts])) == 1).sum())
    return alerts.mean(), episodes, score


long_run = []
for det in detectors[2:]:
    once, ep_once, score_once = healthy_alarm_share(det)
    recal, ep_recal, score_recal = healthy_alarm_share(det, recalibrate_every=300)
    long_run.append({"detector": det.name, "alarm_share_calibrate_once": once,
                     "alarm_share_recalibrate_5min": recal, "false_episodes_per_pump_day":
                     ep_once / ((len(healthy) - CALIBRATION_ROWS) / 3600) * 24})
long_run = pd.DataFrame(long_run)
print("Long healthy run (2.5 h)\n", long_run.round(2).to_string(index=False), "\n")

# ---------------------------------------------------------------- 6. business case (PCA)
# Assumptions: 20 pumps, 2 faults per pump per year, EUR 6,500 saved per fault
# caught early, EUR 150 per false call-out, EUR 400/month running cost.
PUMPS, FAULTS_PER_YEAR, VALUE_PER_FAULT, COST_CALLOUT, RUNNING_COST = 20, 2, 6500, 150, 400
detection_rate = np.mean([r["delay"] is not None for r in test_rows[best]])
value = PUMPS * FAULTS_PER_YEAR / 12 * detection_rate * VALUE_PER_FAULT
break_even = (value - RUNNING_COST) / COST_CALLOUT / (PUMPS * 30)
measured = long_run.loc[long_run.detector == best, "false_episodes_per_pump_day"].item()
business = pd.DataFrame([{"detector": best, "value_eur_per_month": value,
                          "break_even_false_callouts_per_pump_day": break_even,
                          "measured_false_callouts_per_pump_day": measured}])
print("Business case\n", business.round(2).to_string(index=False), "\n")

# ---------------------------------------------------------------- 7. save
results.to_csv("results/test_results.csv", index=False)
tuning.to_csv("results/tuning_dev.csv", index=False)
by_family.to_csv("results/error_analysis_by_fault_type.csv", index=False)
long_run.to_csv("results/long_healthy_run.csv", index=False)
business.to_csv("results/business_case.csv", index=False)
checks.to_csv("results/data_validation.csv", index=False)
json.dump(chosen, open("results/chosen_settings.json", "w"), indent=2, ensure_ascii=False)

# Experiment log: one line per run of this script (settings + key results).
log_row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "calibration_rows": CALIBRATION_ROWS, "max_false_alarm_rate": MAX_FALSE_ALARM_RATE,
           **{f"scale_{k}": v for k, v in chosen.items()},
           **{f"f1_{r.detector}": round(r.f1, 3) for r in results.itertuples()},
           **{f"far_{r.detector}": round(r.false_alarm_rate, 3) for r in results.itertuples()}}
log = Path("results/runs_log.csv")
pd.DataFrame([log_row]).to_csv(log, mode="a", header=not log.exists(), index=False)

# Figure: F1 and false alarm rate per detector
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(results))
ax.bar(x - 0.2, results["f1"], 0.4, label="F1 (higher is better)", color="#3b6fb6")
ax.bar(x + 0.2, results["false_alarm_rate"], 0.4, label="False alarm rate (lower is better)", color="#d9822b")
ax.axhline(MAX_FALSE_ALARM_RATE, ls="--", color="grey", lw=1)
ax.text(-0.45, MAX_FALSE_ALARM_RATE + 0.02, "20% false alarm limit", ha="left", fontsize=8, color="grey")
ax.set_xticks(x, results["detector"], fontsize=9)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Detectors on the 17 TEST runs")
fig.tight_layout()
fig.savefig("figures/results_summary.png")

# Figure: ROC curves
fig, ax = plt.subplots(figsize=(5.5, 5))
for det in detectors[1:]:
    rows = test_rows[det.name]
    fpr, tpr, _ = roc_curve(np.concatenate([r["y"] for r in rows]), np.concatenate([r["score"] for r in rows]))
    auc = results.loc[results.detector == det.name, "auc"].item()
    ax.plot(fpr, tpr, label=f"{det.name} (AUC {auc:.2f})")
ax.plot([0, 1], [0, 1], ls=":", color="grey")
ax.set_xlabel("False alarm rate")
ax.set_ylabel("Recall (share of fault seconds detected)")
ax.set_title("ROC curves on TEST runs")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/roc_test.png")

# Figure: one example run with the PCA score
example = "valve2/0"
r = next(r for r in test_rows[best] if r["run"] == example)
t = np.arange(len(r["y"])) + CALIBRATION_ROWS
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.fill_between(t, 0, 1, where=r["y"] == 1, transform=ax.get_xaxis_transform(), color="#f3c6c6", label="True fault period")
ax.plot(t, r["score"], color="#3b6fb6", lw=1, label="Anomaly score (PCA T²+Q)")
ax.axhline(1, color="black", ls="--", lw=1, label="Alert threshold")
ax.fill_between(t, 0, 0.06, where=r["pred"] == 1, transform=ax.get_xaxis_transform(), color="#c0392b", label="Alert")
ax.set_yscale("log")
ax.set_xlabel("Seconds since start of run")
ax.set_title(f"Example TEST run {example}: {describe(example)}")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/example_run_valve2_0.png")

# Figure: long healthy run, calibrate once vs recalibrate every 5 minutes
pca = PCAT2QDetector(chosen["PCA T²+Q"])
_, _, s_once = healthy_alarm_share(pca)
_, _, s_recal = healthy_alarm_share(pca, recalibrate_every=300)
minutes = np.arange(len(healthy))[CALIBRATION_ROWS:] / 60
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(minutes, s_once[CALIBRATION_ROWS:], lw=0.8, color="#d9822b", label="Calibrated once at the start", zorder=3)
ax.plot(minutes, s_recal[CALIBRATION_ROWS:], lw=0.8, color="#3b6fb6", label="Recalibrated every 5 minutes")
ax.axhline(1, color="black", ls="--", lw=1, label="Alert threshold")
ax.set_yscale("log")
ax.set_xlabel("Minutes into the fault-free recording")
ax.set_ylabel("PCA T²+Q score")
ax.set_title("Drift: the score rises on healthy data over time")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/long_healthy_run.png")
print("Saved tables to results/ and figures to figures/")
