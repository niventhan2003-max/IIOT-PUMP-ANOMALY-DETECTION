# Week 3 · Solution Design and Data Audit

## Architecture

```
SKAB CSV files ──► data.py ──► detectors.py ──► alert rule ──► dashboard.py
 (download_data.py)  load +       calibrate on     5 of last 10 s   live replay
                     validate     first 400 s,     above threshold  for operators
                                  score each second
                         │
                         └──► run.py: tune on DEV, test on TEST, save results/ and figures/
```

| Design question | Decision |
|---|---|
| Target | `anomaly` (0/1) per second, used **only for evaluation**; detectors never see it |
| Timing | One score per reading (1 Hz), using only readings up to that second |
| Data split | DEV = `valve1` (16 runs) for tuning; TEST = `valve2` + `other` (17 runs) for the final result. Inside each run: first 400 s = calibration, the rest = evaluation |
| Baselines | "Always alarm" and the 3-sigma rule |
| Constraints | No labelled faults → unsupervised; operator trust → false alarm rate ≤ 20%; reproducible → one command, fixed seed |

## Data audit (results of `python eda.py`)

| Check | Result |
|---|---|
| Size | 34 fault runs, 37,401 seconds (10.4 hours), plus a 2.5-hour fault-free recording |
| Missing values | None |
| Balance | 35% of seconds are faulty, so F1 alone is misleading (always alarming scores 0.71) |
| Data quality | All 35 files pass `data.validate()` (columns, missing values, time order, 0/1 labels, physical ranges) |
| Excluded | `other/2`: its fault starts at second 104, inside the 400 s calibration window |

**What the EDA showed, and the design decision it led to**

| Finding | Figure | Decision |
|---|---|---|
| Normal sensor levels jump between runs (e.g. flow rate about 32 in early runs, about 125 in later ones) | `figures/eda_run_levels.png` | Calibrate every run on its own first 400 s, not one global model |
| Normal and fault distributions overlap for every sensor | `figures/eda_distributions.png` | A single-sensor limit cannot separate them well; also try multivariate detectors |
| Vibration, current, motor temperature and flow are strongly correlated (r ≈ 0.8–0.97) | `figures/eda_correlation.png` | PCA suits this data: it models how sensors move together |
| Faults change some sensors gradually (e.g. motor temperature in valve runs) | `figures/eda_example_run.png` | Expect delays for valve faults; smooth alerts over 10 s |

## Model plan

| Detector | Why |
|---|---|
| Always alarm | Lower bound that every real detector must beat |
| 3-sigma / tuned sigma rule | What an engineer would set by hand; easy to explain |
| Isolation Forest | Standard machine-learning detector, no labels needed |
| PCA T²+Q | Classic multivariate process monitoring; uses the sensor correlations found in the EDA |

## Tool stack

| Need | Tool |
|---|---|
| Data and models | pandas, NumPy, scikit-learn |
| Charts | Matplotlib (reports), Altair (dashboard) |
| Dashboard | Streamlit |
| Versioning | Git and GitHub; pinned versions in `requirements.txt` |
| Experiment tracking | `results/runs_log.csv` (one line per run of `run.py`) |
