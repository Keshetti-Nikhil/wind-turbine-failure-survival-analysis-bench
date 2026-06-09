"""Tests for the survival metrics."""

from __future__ import annotations

import numpy as np

from wtsa.bench import metrics as M


def test_concordance_perfect() -> None:
    # risk perfectly inverse to survival time => C = 1.
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([True, True, True, True])
    risk = np.array([4.0, 3.0, 2.0, 1.0])
    assert M.concordance_index(risk, time, event) == 1.0


def test_concordance_random_is_half() -> None:
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([True, True, True, True])
    risk = np.zeros(4)  # all tied => every comparable pair counts a half
    assert abs(M.concordance_index(risk, time, event) - 0.5) < 1e-9


def test_concordance_respects_censoring() -> None:
    # a censored short time is not comparable as a "failed first" case.
    time = np.array([1.0, 5.0])
    event = np.array([False, True])  # first is censored at t=1
    risk = np.array([9.0, 0.0])
    # only the event at t=5 anchors a pair, and nothing is observed after it.
    assert M.concordance_index(risk, time, event) == 0.5


def test_horizon_auc_perfect() -> None:
    time = np.array([10.0, 20.0, 200.0, 200.0])
    event = np.array([True, True, False, False])
    risk = np.array([0.9, 0.8, 0.2, 0.1])
    assert M.horizon_auc(risk, time, event, horizon=160) == 1.0


def test_integrated_brier_bounds() -> None:
    n = 200
    rng = np.random.default_rng(0)
    time = rng.uniform(1, 160, n)
    event = rng.random(n) < 0.4
    grid = np.linspace(1, 160, 10)
    surv = np.tile(np.linspace(1.0, 0.5, 10)[:, None], (1, n))
    ibs = M.integrated_brier_score(surv, grid, time, event)
    assert 0.0 <= ibs <= 1.0


def test_calibration_zero_when_matching_km() -> None:
    rng = np.random.default_rng(1)
    n = 500
    time = rng.uniform(1, 160, n)
    event = rng.random(n) < 0.4
    ct, cs = _km(time, event)
    idx = int(np.searchsorted(ct, 160, side="right") - 1)
    truth = float(cs[idx])
    err = M.calibration_error(np.full(n, truth), time, event, 160)
    assert err < 1e-9


def _km(time: np.ndarray, event: np.ndarray):  # type: ignore[no-untyped-def]
    from wtsa.models.survival import km_curve

    return km_curve(time, event)
