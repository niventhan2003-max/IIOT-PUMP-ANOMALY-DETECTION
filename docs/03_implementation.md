# Week 5 · Implementation

## Project layout

| File | Role |
|---|---|
| `download_data.py` | Downloads SKAB into `data/` (git clone, zip as fallback) |
| `data.py` | Loads runs in time order, **validates every file**, holds all settings |
| `eda.py` | Data audit: summary table and four charts |
| `detectors.py` | The detectors and the 5-of-10-second alert rule |
| `run.py` | Tuning, testing, analysis, figures and the experiment log |
| `dashboard.py` | Streamlit live-replay dashboard |

## Pipeline

```
python download_data.py   →  data/            raw CSV files, never edited
python eda.py             →  figures/eda_*    data audit
python run.py             →  results/*.csv    tables, data check, experiment log
                             figures/*.png    result charts
streamlit run dashboard.py                    operator view
```

## Data validation

Every file is checked by `data.validate()` when it is loaded. A run with a problem stops the
pipeline with a clear error, so no result is ever computed on broken data.

| Check | Rule |
|---|---|
| Schema | All 8 sensor columns and the `anomaly` label are present |
| Completeness | No missing values; at least 500 rows |
| Consistency | Timestamps in order, no duplicates |
| Validity | Labels are 0 or 1; each sensor inside its physical range (e.g. current 0–10 A, voltage 0–400 V) |

The result for every file is saved in `results/data_validation.csv` (35 of 35 files pass).

## Preventing data leakage

| Risk | Prevention |
|---|---|
| Tuning on test data | Thresholds chosen on DEV (`valve1`) only; TEST runs are used once, at the end |
| Using future readings | Detectors are fitted on the first 400 s and score each second using only that calibration |
| Labels reaching the detector | The `anomaly` column is never passed to `fit()`; it is used only to compute metrics |
| Calibration window containing a fault | `other/2` excluded |

## Reproducibility and experiment tracking (light MLOps)

- Package versions are pinned in `requirements.txt`; random seed fixed (`random_state=42`).
- `python run.py` rebuilds every table and figure from the raw data in about a minute.
- Each time `run.py` runs, it adds one line to `results/runs_log.csv` with the date, the
  settings (calibration window, false-alarm limit, chosen thresholds) and the F1 and false alarm
  rate of every detector. This shows how results change when settings change.
- Code is versioned with Git and published on GitHub.
