"""Orchestration: generate cohort, train/test split, fit each model, score, chart."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from wtsa.bench import metrics as M
from wtsa.data.generate import Cohort, generate
from wtsa.models.survival import CoxPH, KaplanMeier, NaiveClassifier, WeibullAFT
from wtsa.types import DataSpec, Model, ModelResult

_MODELS = {
    Model.KAPLAN_MEIER: KaplanMeier,
    Model.COX_PH: CoxPH,
    Model.WEIBULL_AFT: WeibullAFT,
    Model.NAIVE_CLASSIFIER: NaiveClassifier,
}


def _subset(c: Cohort, idx: np.ndarray) -> Cohort:
    return replace(c, x=c.x[idx], time=c.time[idx], event=c.event[idx], true_time=c.true_time[idx])


def run(out_dir: Path, spec: DataSpec) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort = generate(spec)
    rng = np.random.default_rng(spec.seed + 1)
    n = cohort.x.shape[0]
    perm = rng.permutation(n)
    cut = int(0.7 * n)
    train = _subset(cohort, perm[:cut])
    test = _subset(cohort, perm[cut:])
    grid = np.linspace(1.0, float(spec.horizon), 30)

    results: list[ModelResult] = []
    curves: dict[str, list[float]] = {}
    for model, cls in _MODELS.items():
        fitted = cls().fit(train)
        risk = fitted.risk_score(test.x)
        surv = np.vstack([fitted.survival(test.x, float(t)) for t in grid])
        surv_h = fitted.survival(test.x, float(spec.horizon))
        curves[model.value] = surv.mean(axis=1).tolist()
        default_n: int = train.x.shape[0]
        n_train = int(getattr(fitted, "n_train", default_n))
        results.append(
            ModelResult(
                model=model,
                concordance=M.concordance_index(risk, test.time, test.event),
                ibs=M.integrated_brier_score(surv, grid, test.time, test.event),
                calibration_error=M.calibration_error(surv_h, test.time, test.event, spec.horizon),
                horizon_auc=M.horizon_auc(risk, test.time, test.event, spec.horizon),
                uses_censored=fitted.uses_censored,
                n_train=n_train,
            )
        )

    summary = {
        "spec": spec.model_dump(),
        "total_turbine_days": cohort.total_turbine_days,
        "n_test": int(test.x.shape[0]),
        "event_rate": float(cohort.event.mean()),
        "grid": grid.tolist(),
        "results": [r.model_dump() for r in results],
        "mean_survival_curves": curves,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    from wtsa.viz.charts import render_all

    render_all(results, grid, curves, cohort, Path("results/figures"))
    return summary
