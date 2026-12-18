# IIoT Anomaly Monitor: Real-Time Fault Detection for an Industrial Pump

A simple system that watches eight pump sensors, learns what "normal" looks like, and raises
an alert in real time when the pump starts behaving abnormally.

| | |
|---|---|
| **Author** | Niventhan Devanand (GH1045928) |
| **Module** | M516 Business Project in Big Data & AI, Gisma University of Applied Sciences |
| **Video demo** | (https://drive.google.com/file/d/1tTJMQ1zL5hgfYJchWfCRs4GhXQIWSaFF/view?usp=sharing) ||
| **Dataset** | Skoltech Anomaly Benchmark (SKAB) v0.9, <https://github.com/waico/SKAB> (GPL-3.0) |

![Dashboard during a fault: the score crosses the threshold and an alert fires](figures/dashboard_live_alert.png)

---

## Quick start

You need **Python 3.9–3.12** (on a Mac, `/usr/bin/python3` works) and an internet connection
for the first download.

```bash
git clone https://github.com/niventhan2003-max/IIOT-PUMP-ANOMALY-DETECTION.git
cd IIOT-PUMP-ANOMALY-DETECTION
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_data.py            # downloads SKAB into data/ (about 30 MB)
python eda.py                      # data audit: summary table and 4 charts in figures/
python run.py                      # tunes, tests and saves results/ and figures/ (about 1 minute)
streamlit run dashboard.py         # opens the dashboard at http://localhost:8501
```

Stop the dashboard with **Ctrl + C**.

---

## The problem

Industrial pumps fail through faults such as leaks, cavitation, closed valves or an unbalanced
rotor. Noticed late, they cause damage and unplanned downtime. Fixed alarm limits either miss
slow faults or raise too many false alarms. This project asks: **can a simple, explainable
detector spot pump faults in real time from sensor data, with few enough false alarms for a
maintenance team to trust it?**

## The data

SKAB records a water-circulation testbed at Skoltech, driven by a centrifugal pump. Eight
sensors are sampled once per second: two vibration sensors, motor current, voltage, pressure,
fluid temperature, motor temperature and flow rate. Each of the 34 fault recordings starts with
normal operation and then contains one labelled fault (valve closed, leak, rotor imbalance,
water level change, cavitation or hot water).

| Split | Runs | Used for |
|---|---|---|
| DEV | `valve1` (16 runs) | choosing each detector's alert threshold |
| TEST | `valve2` + `other` (17 runs) | the final, honest evaluation |
| Excluded | `other/2` | its fault starts at second 104, inside the calibration window |

## What the data shows (EDA)

`python eda.py` checks the data before any modelling: 37,401 labelled seconds in 34 runs, no
missing values, 35% of seconds faulty. Three findings shaped the design:

- **Normal levels jump between runs** (for example, flow rate is about 32 in early runs and
  about 125 in later ones), so every run is calibrated on its own first 400 seconds.
- **Normal and fault values overlap** for every sensor, so one simple limit per sensor is not enough.
- **Sensors are strongly correlated** (vibration, current, temperature and flow, r ≈ 0.8–0.97),
  which suits PCA, a method that models how sensors move together.

![Normal sensor levels shift from run to run](figures/eda_run_levels.png)

## How it works

```
sensors (1 reading/s) → detector learns "normal" from the first 400 s → score every new reading
      → alert if 5 of the last 10 seconds are above the threshold → dashboard
```

1. **Data check:** every file is validated when loaded (columns, missing values, time order,
   0/1 labels, physical sensor ranges). Any problem stops the run with a clear error.
   All 35 files pass (`results/data_validation.csv`).
2. **Calibration:** each detector learns normal behaviour from the first 400 seconds of a run.
   The fault labels are never used by the detector.
3. **Detectors compared:**
   - *Always alarm*: a baseline that alarms all the time. Any real detector must beat it.
   - *3-sigma and 6-sigma rules*: alert when any sensor is 3 (or 6) standard deviations from normal.
   - *Isolation Forest*: a machine-learning model that isolates unusual readings.
   - *PCA T²+Q*: learns how the sensors normally move together. T² catches unusual values; Q
     catches readings that break the normal pattern between sensors.
4. **Tuning on DEV only:** for each detector, the threshold with the best F1 score is chosen,
   provided the false alarm rate stays at or below **20%** (the business rule).
5. **Testing on TEST:** each detector is scored on the 17 runs it never saw during tuning.
6. **Experiment log:** every run of `run.py` adds one line (date, settings, F1 and false alarm
   rate per detector) to `results/runs_log.csv`.

## Results (17 TEST runs)

| Detector | Precision | Recall | F1 (95% CI) | False alarm rate | Faults detected | Median delay | AUC |
|---|---|---|---|---|---|---|---|
| Always alarm | 0.55 | 1.00 | 0.71 | 100% | 17/17 | – | – |
| 3-sigma | 0.70 | 0.88 | 0.78 (0.72–0.83) | 44.3% | 17/17 | 1 s | 0.80 |
| 6-sigma | 0.79 | 0.55 | 0.65 (0.46–0.78) | 17.4% | 15/17 | 18 s | 0.80 |
| Isolation Forest | 0.74 | 0.77 | 0.75 (0.68–0.82) | 31.9% | 17/17 | 5 s | 0.77 |
| **PCA T²+Q** | **0.78** | **0.57** | **0.66 (0.49–0.79)** | **19.7%** | **15/17** | **61 s** | **0.80** |

- **3-sigma** has the best F1, but it raises false alarms on 44% of normal seconds, which is far
  too many for a real plant.
- **PCA T²+Q** is the recommended detector: the highest precision within the 20% limit, it
  catches 15 of 17 faults, and its two statistics explain *why* an alert fired.
- **Hard cases:** leaks (F1 0.50) and cavitation (0.52) change the signals only slightly. Runs
  `other/3` (leak) and `other/13` (cavitation) were missed.
- **Drift:** on the 2.5-hour fault-free recording, PCA is in alert 93% of the time if it is
  calibrated only once; recalibrating every 5 minutes brings this down to 58%.
- **Business case:** with the assumptions in `run.py`, catching faults is worth about
  €19,100 per month for 20 pumps, but the system only pays off below about 0.21 false call-outs
  per pump per day. The measured rate is about 67.

**Recommendation:** run the system in **shadow mode** on one pump (alerts are logged and checked
by technicians, not acted on automatically) while drift handling is improved.

![Detector comparison](figures/results_summary.png)

## The dashboard

Choose a recording and a detector in the sidebar and press **Start replay**. The run plays back
as if the sensors were live: the score line, the true fault period (red band), alerts (dark red
bar), the selected sensors and a status card that switches from Normal to ALERT. Below the
charts is the results table for all detectors.

## Files

```
├── download_data.py   downloads SKAB into data/
├── data.py            loads and validates the runs; settings (400 s calibration, DEV/TEST split, 20% rule)
├── eda.py             data audit: summary and four charts
├── detectors.py       the five detectors and the 5-of-10-second alert rule
├── run.py             tuning, testing, error analysis, drift check, business case, figures
├── dashboard.py       one-page Streamlit dashboard
├── requirements.txt   package versions
├── docs/              weekly project documents (see below)
├── results/           result tables, data check and experiment log (CSV)
└── figures/           charts from eda.py and run.py, plus dashboard screenshots
```

## Project documents

| Week | Document | Contents |
|---|---|---|
| 1 | [`docs/01_project_initiation.md`](docs/01_project_initiation.md) | Problem statement, feasibility, stakeholders, MoSCoW, MVP, risks |
| 3 | [`docs/02_solution_design.md`](docs/02_solution_design.md) | Architecture, data audit (EDA), model plan, tool stack |
| 5 | [`docs/03_implementation.md`](docs/03_implementation.md) | Pipeline, data validation, leakage prevention, experiment tracking |
| 7 | [`docs/04_evaluation.md`](docs/04_evaluation.md) | Verdict, baselines, error analysis, drift, business case |
| 9 | [`docs/05_documentation.md`](docs/05_documentation.md) | Executive summary, model card, data dictionary, retraining guide, handover, changelog |

## Limitations and next steps

- All data comes from one laboratory testbed with deliberately induced, short faults.
- False alarms grow over long periods because normal behaviour drifts. Next step: automatic
  recalibration on confirmed-normal data.
- Leaks and cavitation need better features (for example, vibration frequency features).
- Business figures rest on assumed costs, not data from a real operator.

## References

Katser, I.D. and Kozitsin, V.O. (2020) *Skoltech Anomaly Benchmark (SKAB)* [Dataset]. Kaggle. doi:10.34740/KAGGLE/DSV/1693952.

Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) 'Isolation forest', in *2008 Eighth IEEE International Conference on Data Mining*. Pisa: IEEE, pp. 413–422.

MacGregor, J.F. and Kourti, T. (1995) 'Statistical process control of multivariate processes', *Control Engineering Practice*, 3(3), pp. 403–414.

Pedregosa, F. *et al.* (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.
