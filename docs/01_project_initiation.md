# Week 1 · Project Initiation

## Problem statement

| | |
|---|---|
| **Context** | A pump-driven water circulation loop (SKAB testbed, Skoltech) is monitored by 8 sensors at 1 Hz: two vibration sensors, motor current, voltage, pressure, motor temperature, fluid temperature and flow rate. |
| **Problem** | Faults such as closed valves, leaks, rotor imbalance and cavitation are noticed late, so maintenance cannot step in before damage or downtime. There is not enough labelled fault data to train a classifier for every fault type. |
| **Objective** | Flag abnormal behaviour in real time from the sensor stream, without needing labelled faults for training. |
| **Success metric** | Best F1 on held-out runs **with a false alarm rate of at most 20%**, compared with a 3-sigma rule and an "always alarm" baseline. |

**Business objective:** reduce unplanned pump downtime by catching faults early, without flooding
the maintenance team with false call-outs.
**Data science objective:** an unsupervised detector, fitted on normal data only, that maximises
F1 on unseen fault runs while keeping the false alarm rate at or below 20%.

## Feasibility

| Question | Rating | Evidence |
|---|---|---|
| Data available | 🟢 | SKAB v0.9 is public: 35 CSV files, 46,806 labelled readings, no missing values |
| Legal / ethical | 🟢 | GPL-3.0 licence allows academic use with credit; machine data only, no personal data |
| Technical | 🟢 | Small tabular data (about 30 MB), standard Python; replaying recordings simulates a live feed |
| Business value | 🟠 | Only proven if the detector beats simple rules **and** keeps false alarms low (checked in Week 7) |

**Verdict:** go, with the 20% false-alarm limit as a hard requirement.

## Stakeholders

| Stakeholder | Interest | Success criterion |
|---|---|---|
| Maintenance team lead (customer) | Fewer surprise breakdowns, no alarm fatigue | Faults flagged early; at most 1 in 5 normal seconds alarmed |
| Operations manager (sponsor) | Uptime and cost | Value of caught faults exceeds call-out and running costs |
| Control-room operator (end user) | A screen they can trust | Clear status, score and alert history |
| Data / ML owner | Reproducible and retrainable | One command rebuilds every number |

## MoSCoW priorities

| Priority | Feature |
|---|---|
| **Must** | Detector fitted on normal data only · smoothed alerts · evaluation against baselines and the false-alarm limit · reproducible run |
| **Should** | Live replay dashboard · comparison of several detector types · error analysis by fault type |
| **Could** | Drift check on a long healthy run · simple business case · experiment log |
| **Won't** | Real hardware connection · fault-type classification · deep learning models · automatic work orders |

## MVP and milestones

**MVP:** a detector that learns normal behaviour from the first 400 seconds of a run and raises
smoothed alerts on the rest, evaluated on held-out runs against simple baselines.

| Week | Milestone | Document |
|---|---|---|
| 1 | Problem, feasibility, stakeholders, plan | this document |
| 3 | Design and data audit (EDA) | `02_solution_design.md` |
| 5 | Working pipeline with validation and experiment log | `03_implementation.md` |
| 7 | Evaluation, error analysis, business case, drift | `04_evaluation.md` |
| 9 | Documentation: model card, data dictionary, handover | `05_documentation.md` |
| 11 | Hand-in: report, repository, video | — |

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| F1 looks good only because many seconds are faulty | High | High | Always-alarm baseline and false-alarm limit agreed before modelling |
| Tuning leaks test information | Medium | High | All tuning on DEV runs (valve1) only |
| Normal sensor levels differ between runs | Medium | High | Check in EDA; calibrate each run separately |
| A complex model does not beat simple rules | High | Medium | Build the 3-sigma baseline first and always report it |
| Testbed results do not hold over long operation | Medium | High | Test on the 2.5-hour healthy recording in Week 7 |
