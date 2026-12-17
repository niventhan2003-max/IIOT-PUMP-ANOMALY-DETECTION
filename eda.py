"""Exploratory data analysis (data audit) of the SKAB runs.

Answers four questions before any modelling:
    1. How much data is there, and is any of it missing?   -> results/eda_summary.csv
    2. Do sensors look different during faults?            -> figures/eda_distributions.png
    3. How are the sensors related in normal operation?    -> figures/eda_correlation.png
    4. Do normal sensor levels change from run to run?     -> figures/eda_run_levels.png
    (plus one example run with its fault period            -> figures/eda_example_run.png)

Usage:  python eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import CALIBRATION_ROWS, SENSORS, describe, load_runs  # noqa: E402

NAMES = {"Accelerometer1RMS": "Vibration 1", "Accelerometer2RMS": "Vibration 2", "Current": "Motor current",
         "Pressure": "Pressure", "Temperature": "Motor temperature", "Thermocouple": "Fluid temperature",
         "Voltage": "Motor voltage", "Volume Flow RateRMS": "Flow rate"}
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

runs = load_runs()
all_rows = pd.concat([df.assign(run=name) for name, df in runs.items()])

# 1. Size, balance and missing values -------------------------------------------
summary = pd.DataFrame({
    "runs": [len(runs)],
    "rows": [len(all_rows)],
    "hours_of_data": [round(len(all_rows) / 3600, 1)],
    "faulty_share": [round(all_rows["anomaly"].mean(), 3)],
    "missing_values": [int(all_rows[SENSORS].isna().sum().sum())],
    "shortest_run_s": [min(len(df) for df in runs.values())],
    "longest_run_s": [max(len(df) for df in runs.values())],
})
summary.to_csv("results/eda_summary.csv", index=False)
print("Data summary\n", summary.to_string(index=False), "\n")
stats = all_rows.groupby("anomaly")[SENSORS].mean().T.rename(columns={0: "normal mean", 1: "fault mean"})
stats["change %"] = (stats["fault mean"] / stats["normal mean"] - 1) * 100
print("Sensor means, normal vs fault\n", stats.round(2).to_string(), "\n")

# 2. Distributions: normal vs fault ----------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, s in zip(axes.flat, SENSORS):
    lo, hi = all_rows[s].quantile([0.005, 0.995])
    bins = np.linspace(lo, hi, 50)
    ax.hist(all_rows.loc[all_rows.anomaly == 0, s], bins, density=True, alpha=0.6, color="#3b6fb6", label="Normal")
    ax.hist(all_rows.loc[all_rows.anomaly == 1, s], bins, density=True, alpha=0.6, color="#d9822b", label="Fault")
    ax.set_title(NAMES[s], fontsize=10)
    ax.set_yticks([])
axes.flat[0].legend(fontsize=8)
fig.suptitle("Sensor distributions: normal vs fault seconds (all 34 runs)")
fig.tight_layout()
fig.savefig("figures/eda_distributions.png")

# 3. Correlation between sensors during normal operation -------------------------
corr = all_rows.loc[all_rows.anomaly == 0, SENSORS].corr().rename(index=NAMES, columns=NAMES)
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(8), corr.columns, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(8), corr.index, fontsize=9)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation between sensors in normal operation")
fig.tight_layout()
fig.savefig("figures/eda_correlation.png")

# 4. Normal levels per run: why each run gets its own calibration ----------------
levels = pd.DataFrame({name: df[SENSORS].iloc[:CALIBRATION_ROWS].mean() for name, df in runs.items()}).T
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
for ax, s in zip(axes.flat, ["Temperature", "Thermocouple", "Pressure", "Volume Flow RateRMS"]):
    ax.plot(range(len(levels)), levels[s], "o-", ms=3.5, color="#3b6fb6")
    ax.set_title(f"{NAMES[s]}: mean of the first {CALIBRATION_ROWS} s (healthy)", fontsize=10)
for ax in axes[1]:
    ax.set_xlabel("Run (in recording order)")
fig.suptitle("Normal sensor levels shift from run to run")
fig.tight_layout()
fig.savefig("figures/eda_run_levels.png")

# Example run ---------------------------------------------------------------------
name = "valve1/0"
df = runs[name].reset_index(drop=True)
fig, axes = plt.subplots(4, 1, figsize=(12, 7.5), sharex=True)
for ax, s in zip(axes, ["Accelerometer1RMS", "Temperature", "Pressure", "Volume Flow RateRMS"]):
    ax.fill_between(df.index, 0, 1, where=df["anomaly"] == 1, transform=ax.get_xaxis_transform(),
                    color="#f3c6c6", label="Fault period")
    ax.plot(df.index, df[s], lw=0.8, color="#3b6fb6")
    ax.set_ylabel(NAMES[s], fontsize=9)
axes[0].legend(fontsize=8, loc="upper left")
axes[-1].set_xlabel("Seconds")
fig.suptitle(f"Example run {name}: {describe(name)}")
fig.tight_layout()
fig.savefig("figures/eda_example_run.png")
print("Saved EDA figures to figures/ and the summary to results/eda_summary.csv")
