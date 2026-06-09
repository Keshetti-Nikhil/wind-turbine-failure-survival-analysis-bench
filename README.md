# wind-turbine-failure-survival-analysis-bench

[![CI](https://github.com/Keshetti-Nikhil/wind-turbine-failure-survival-analysis-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Keshetti-Nikhil/wind-turbine-failure-survival-analysis-bench/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![mypy strict](https://img.shields.io/badge/mypy-strict-2a6db2.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A right-censored **survival-analysis** benchmark on a fleet of wind turbines —
**720,148 turbine-days** across 5,400 turbines, 70% of them still running when the
study ends. It pits four models — **Kaplan–Meier**, **Cox proportional hazards**,
**Weibull AFT**, and a **censoring-naive classifier** — on concordance, integrated
Brier score, horizon calibration, and failed-by-horizon AUC. Cox, Weibull, and KM
are implemented from scratch in NumPy (partial-likelihood gradient ascent, Breslow
baseline hazard, Weibull MLE, IPCW Brier).

> **Headline finding — concordance is a trap.** All three covariate models tie at
> **C-index 0.837 / AUC 0.897**: ranking turbines by risk is easy and a plain
> classifier does it just as well as Cox. So a practitioner who picks a model by
> concordance would happily ship the naive classifier. They shouldn't. It labels
> every censored turbine a non-failure, so it trains on **1,299 failures instead of
> 4,200 turbines**, lands the **worst calibration (0.023 vs 0.013)**, and cannot
> produce a survival curve or remaining-useful-life at all. The parametric
> **Weibull AFT wins the proper score (IBS 0.071)** by modeling the wear-out hazard
> and the censoring the classifier throws away.

## Results (5,400 turbines · 720k turbine-days · seed 40519 · 30% event rate)

| Model | C-index | IBS ↓ | Calib err ↓ | Horizon AUC | Uses censored? | n_train |
|---|---|---|---|---|---|---|
| kaplan_meier | 0.500 | 0.110 | 0.016 | 0.500 | yes | 4,200 |
| cox_ph | 0.837 | 0.079 | **0.013** | 0.897 | yes | 4,200 |
| **weibull_aft** | 0.837 | **0.071** | 0.014 | 0.897 | yes | 4,200 |
| naive_classifier | 0.837 | 0.076 | **0.023** | 0.897 | **no** | **1,299** |

*C-index and AUC are ranking metrics; IBS and calibration are proper scores of the
predicted probabilities. The censoring-naive classifier matches on ranking and fails
on the scores that measure absolute risk.*

## Two ways to be useless

- **Kaplan–Meier** is the population-average failure: perfectly fine calibration
  (0.016) but **C-index 0.500** — it gives every turbine the same curve, so it can
  never tell you *which* turbine to service first.
- **The naive classifier** is the opposite failure. It ranks turbines well
  (C-index 0.837), but it treats a censored turbine — one that simply has not failed
  *yet* — as a confirmed non-failure. Censoring hides failures, so the observed
  event rate (0.30) understates true risk, and the model is biased low: **worst
  calibration in the arena**, and no notion of *when* a turbine fails.
- **Cox** and **Weibull** use the censored rows correctly via the partial likelihood
  / censored Weibull MLE. Weibull, being parametric and matched to the wear-out
  hazard (shape *k* ≈ 1.7 > 1), edges Cox on the integrated Brier score.

The lesson is the everyday one in reliability and churn modeling: **a classifier
that ignores censoring can rank fine and still be wrong about absolute risk.** Score
with Brier and calibration, not just concordance/AUC.

## Architecture

```mermaid
flowchart LR
    G[generate: covariates + Weibull TTF + censoring] --> S[train/test split]
    S --> A[kaplan_meier]
    S --> B[cox_ph]
    S --> C[weibull_aft]
    S --> D[naive_classifier]
    A & B & C & D --> M[metrics: C-index / IBS / calibration / AUC]
    M --> R[runs/latest/summary.json]
    M --> F[results/figures/*.png]
```

## Charts

| | |
|---|---|
| ![concordance](results/figures/chart_1.png) | ![ibs](results/figures/chart_2.png) |
| ![calibration](results/figures/chart_3.png) | ![horizon auc](results/figures/chart_4.png) |
| ![survival curves](results/figures/chart_5.png) | ![censoring](results/figures/chart_6.png) |

## Test pyramid

- `test_data.py` — generator shapes, determinism, censoring ≤ horizon, heavy-censoring regime, condition→earlier failure
- `test_metrics.py` — concordance (perfect / random / censoring-aware), horizon AUC, IBS bounds, calibration zero-point
- `test_models.py` — KM cannot discriminate, Cox recovers hazard sign, Weibull shape > 1, naive drops censored, naive worse-calibrated than Cox
- `test_runner.py` — end-to-end summary + 6 figures, covariate models beat KM

20 tests, `mypy --strict` clean, `ruff` clean.

## Quickstart

```bash
make install        # uv sync --extra dev
make bench          # writes runs/latest/summary.json + results/figures/*.png
make test           # 20 tests
wtsa info           # cohort spec
```

The benchmark is fully offline and deterministic (seeded NumPy); no model libraries
— Kaplan–Meier, Cox partial likelihood, Breslow baseline, Weibull MLE, and the IPCW
Brier score are all implemented in `src/wtsa`.

## Report

A deep write-up — the censoring mechanism, why the partial likelihood needs the
censored rows, the IPCW Brier score, and why ranking and calibration disagree — is
at [`docs/research_report.pdf`](docs/research_report.pdf).

## License

MIT
