"""Loading the SKAB runs and the project settings."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"

CALIBRATION_ROWS = 400            # first 400 s of every run = healthy, used to learn "normal"
DEV_GROUPS = ["valve1"]           # used for tuning
TEST_GROUPS = ["valve2", "other"]  # kept back for the final test
EXCLUDED = ["other/2"]            # fault starts at second 104, inside the calibration window
MAX_FALSE_ALARM_RATE = 0.20       # business rule agreed before tuning

# What each run simulates (from the SKAB documentation).
FAULTS = {
    "valve1": "Valve closed at the pump inlet",
    "valve2": "Valve closed at the pump outlet",
    "other/1": "Fluid leak / fluid addition", "other/2": "Fluid leak / fluid addition",
    "other/3": "Fluid leak / fluid addition", "other/4": "Fluid leak / fluid addition",
    "other/5": "Rotor imbalance (sharp)", "other/6": "Rotor imbalance (linear)",
    "other/7": "Rotor imbalance (step)", "other/8": "Rotor imbalance (spike)",
    "other/9": "Rotor imbalance (exponential)",
    "other/10": "Slow increase of water in the circuit",
    "other/11": "Sudden increase of water in the circuit",
    "other/12": "Tank drained until cavitation",
    "other/13": "Two-phase flow into the pump (cavitation)",
    "other/14": "Hot water supplied to the loop",
}


# Physically plausible range of each sensor. Readings outside it point to a
# broken sensor or a changed data format.
RANGES = {"Accelerometer1RMS": (0, 5), "Accelerometer2RMS": (0, 5), "Current": (0, 10),
          "Pressure": (-5, 10), "Temperature": (0, 150), "Thermocouple": (0, 150),
          "Voltage": (0, 400), "Volume Flow RateRMS": (0, 200)}
SENSORS = list(RANGES)


def validate(df, labelled=True):
    """Check one run before it is used. Returns a list of problems (empty = OK)."""
    required = SENSORS + (["anomaly"] if labelled else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        return [f"missing columns: {missing_cols}"]
    problems = []
    if df[required].isna().any().any():
        problems.append(f"{int(df[required].isna().sum().sum())} missing values")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        problems.append("timestamps not in order or duplicated")
    if len(df) < CALIBRATION_ROWS + 100:
        problems.append(f"only {len(df)} rows")
    if labelled and not set(df["anomaly"].unique()) <= {0, 1}:
        problems.append("labels are not 0/1")
    for s, (lo, hi) in RANGES.items():
        bad = int(((df[s] < lo) | (df[s] > hi)).sum())
        if bad:
            problems.append(f"{s}: {bad} values outside [{lo}, {hi}]")
    return problems


def describe(run_name):
    return FAULTS.get(run_name) or FAULTS[run_name.split("/")[0]]


def read_csv(path):
    """SKAB files are ';'-separated with a datetime column."""
    return pd.read_csv(path, sep=";", parse_dates=["datetime"]).set_index("datetime").sort_index()


def load_runs(groups=("valve1", "valve2", "other")):
    """Return {"valve1/0": DataFrame, ...} for every run in the given groups."""
    if not DATA.exists():
        raise SystemExit("No data found. Run `python download_data.py` first.")
    runs = {}
    for group in groups:
        for path in sorted((DATA / group).glob("*.csv"), key=lambda p: int(p.stem)):
            name = f"{group}/{path.stem}"
            runs[name] = read_csv(path)
            problems = validate(runs[name])
            if problems:   # fail loudly: never compute results on broken data
                raise ValueError(f"Data check failed for {name}: {problems}")
    return runs


def load_healthy_run():
    """The 2.5-hour recording with no faults at all."""
    return read_csv(DATA / "anomaly-free" / "anomaly-free.csv")
