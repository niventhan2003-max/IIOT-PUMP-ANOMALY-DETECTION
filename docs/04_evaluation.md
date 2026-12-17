# Week 7 · Solution Evaluation

All numbers come from `python run.py` (tables in `results/`).

## Verdict

**Partly ready.** PCA T²+Q finds 15 of 17 unseen faults at a 19.7% false alarm rate, but false
alarms grow over long periods (drift). Recommendation: a **shadow-mode pilot** on one pump, where
alerts are logged and checked by technicians, not acted on automatically.

## Comparison with baselines (17 TEST runs)

| Detector | Precision | Recall | F1 (95% CI) | False alarm rate | Faults detected | Median delay |
|---|---|---|---|---|---|---|
| Always alarm | 0.55 | 1.00 | 0.71 | 100% | 17/17 | – |
| 3-sigma | 0.70 | 0.88 | 0.78 (0.72–0.83) | 44.3% | 17/17 | 1 s |
| 6-sigma | 0.79 | 0.55 | 0.65 (0.46–0.78) | 17.4% | 15/17 | 18 s |
| Isolation Forest | 0.74 | 0.77 | 0.75 (0.68–0.82) | 31.9% | 17/17 | 5 s |
| **PCA T²+Q** | **0.78** | **0.57** | **0.66 (0.49–0.79)** | **19.7%** | **15/17** | **61 s** |

3-sigma has the best F1 but alarms on 44% of normal seconds, which is far over the limit.
PCA has the highest precision of the detectors near the limit, and its T² and Q statistics
show *why* an alert fired.

## Error analysis (PCA, all runs)

| Fault type | F1 | Note |
|---|---|---|
| Hot water | 0.92 | Clear temperature change |
| Rotor imbalance | 0.80 | Strong vibration change |
| Water level | 0.61 | |
| Valve (inlet) | 0.59 | Detected late, once motor temperature reacts |
| Valve (outlet) | 0.53 | Same |
| Cavitation | 0.52 | `other/13` missed |
| Leak | 0.50 | Recall only 0.34; `other/3` missed |

False alarms happen mostly **after** a fault ends (32% of normal seconds) rather than before it
(6%), because the pump does not return exactly to its old state.

## Drift (2.5-hour fault-free recording)

| Setting | Share of time in alert |
|---|---|
| Calibrated once at the start | 93% |
| Recalibrated every 5 minutes | 58% |

Normal readings slowly move away from the calibration window, so the model needs regular
recalibration before it can run for long periods.

## Business case (assumptions in `run.py`)

20 pumps, 2 faults per pump per year, €6,500 saved per fault caught early, €150 per false
call-out, €400 per month running cost.

| | Value |
|---|---|
| Value of caught faults | about €19,100 per month |
| Break-even false call-outs | 0.21 per pump per day |
| Measured on the long healthy run | about 67 per pump per day |

The detector finds faults, but its false alarm level is far too high for automatic call-outs:
hence the shadow-mode pilot.
