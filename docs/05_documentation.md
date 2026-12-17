# Week 9 · Documentation

## Executive summary

A real-time anomaly detector for an industrial pump, built on the public SKAB dataset (8 sensors
at 1 Hz). Four detectors were compared with an always-alarm baseline on 17 unseen runs. PCA T²+Q
is recommended: it finds 15 of 17 faults at a 19.7% false alarm rate. Because false alarms grow
over long periods (drift), the next step is a shadow-mode pilot on one pump, not automatic
maintenance call-outs.

## Model card: PCA T²+Q detector

| | |
|---|---|
| **What it does** | Gives each sensor reading an anomaly score; raises an alert when at least 5 of the last 10 seconds are above the threshold |
| **How it works** | Standardises the 8 sensors, keeps the principal components explaining 85% of variance, and computes Hotelling's T² and the Q statistic. Each is divided by its 99.5th-percentile limit from calibration; the score is the larger of the two, divided by 3 (tuned on DEV) |
| **Training data** | First 400 seconds of the current run (normal operation only); no labels used |
| **Intended use** | Decision support for operators of pumps similar to the SKAB testbed, in shadow mode |
| **Not intended for** | Triggering maintenance automatically; other machine types without re-tuning; runs where the first 400 s already contain a fault |
| **Performance (TEST)** | Precision 0.78, recall 0.57, F1 0.66, false alarm rate 19.7%, 15/17 faults, median delay 61 s |
| **Known limits** | Weak on leaks and cavitation; slow on valve faults; false alarms rise over long periods unless recalibrated |
| **Ethics** | Machine data only, no personal data. Risk is operational (wasted call-outs or missed faults), so a human checks every alert |

## Data dictionary

| Column | Meaning | Unit | Valid range |
|---|---|---|---|
| `datetime` | Time of the reading (1 per second) | timestamp | increasing, no duplicates |
| `Accelerometer1RMS` | Vibration, sensor 1 | g (RMS) | 0–5 |
| `Accelerometer2RMS` | Vibration, sensor 2 | g (RMS) | 0–5 |
| `Current` | Motor current | A | 0–10 |
| `Pressure` | Pressure in the loop after the pump | bar | -5–10 |
| `Temperature` | Motor temperature | °C | 0–150 |
| `Thermocouple` | Fluid temperature | °C | 0–150 |
| `Voltage` | Motor voltage | V | 0–400 |
| `Volume Flow RateRMS` | Flow rate | l/min | 0–200 |
| `anomaly` | 1 if the second is inside the fault period (evaluation only) | 0/1 | 0 or 1 |
| `changepoint` | 1 at the moment the fault starts or ends (not used) | 0/1 | 0 or 1 |

## Retraining guide

1. Collect at least 400 seconds of confirmed normal operation from the pump.
2. The detector is recalibrated automatically on the first 400 s of every run; for long
   operation, recalibrate regularly (every 5 minutes reduced false alarms from 93% to 58%).
3. To re-tune thresholds after a change (new pump, new sensors), add the new runs to
   `DEV_GROUPS` in `data.py` and run `python run.py`. Check the new line in
   `results/runs_log.csv` before using the new settings.
4. Never tune on the runs used for the final test.

## Handover

| | |
|---|---|
| **Run it** | See the Quick start in `README.md` (7 commands) |
| **Change settings** | `data.py`: calibration window, data split, false-alarm limit, sensor ranges |
| **Add a detector** | Add a class with `fit`, `score`, `predict` to `detectors.py` and list it in `run.py` |
| **Results** | `results/` (tables, data check, experiment log) and `figures/` |
| **Open issues** | Drift handling; better features for leaks and cavitation; testing on real plant data |

## Changelog

| Version | Change |
|---|---|
| 1.0 | Simple five-file version: detectors, evaluation, one-page dashboard |
| 1.1 | Added data validation, EDA script, experiment log and weekly documents |
