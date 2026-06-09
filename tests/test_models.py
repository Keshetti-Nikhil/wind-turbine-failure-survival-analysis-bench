"""Tests for the four survival models and the headline contrasts."""

from __future__ import annotations

from wtsa.bench import metrics as M
from wtsa.data.generate import generate
from wtsa.models.survival import CoxPH, KaplanMeier, NaiveClassifier, WeibullAFT
from wtsa.types import DataSpec


def _cohort(n: int = 3000, seed: int = 11):  # type: ignore[no-untyped-def]
    return generate(DataSpec(n_turbines=n, seed=seed))


def test_kaplan_meier_cannot_discriminate() -> None:
    c = _cohort()
    km = KaplanMeier().fit(c)
    cidx = M.concordance_index(km.risk_score(c.x), c.time, c.event)
    assert abs(cidx - 0.5) < 1e-9


def test_kaplan_meier_survival_is_monotone() -> None:
    c = _cohort()
    km = KaplanMeier().fit(c)
    s_early = km.survival(c.x, 10.0)[0]
    s_late = km.survival(c.x, 150.0)[0]
    assert s_early > s_late


def test_cox_recovers_risk_direction() -> None:
    c = _cohort()
    cox = CoxPH().fit(c)
    # vibration (col 1) shortens life, so its hazard coefficient must be positive.
    assert cox.beta[1] > 0
    cidx = M.concordance_index(cox.risk_score(c.x), c.time, c.event)
    assert cidx > 0.75


def test_weibull_recovers_shape_above_one() -> None:
    c = _cohort()
    w = WeibullAFT().fit(c)
    # wear-out failures => Weibull shape k > 1.
    assert w.k > 1.0
    cidx = M.concordance_index(w.risk_score(c.x), c.time, c.event)
    assert cidx > 0.75


def test_naive_drops_censored_and_flags_it() -> None:
    c = _cohort()
    naive = NaiveClassifier().fit(c)
    assert naive.uses_censored is False
    # it only learned from the observed failures, far fewer than the full cohort.
    assert naive.n_train < c.x.shape[0] // 2


def test_naive_worse_calibrated_than_cox() -> None:
    # ranking ties, but the censoring-naive probabilities are biased at the horizon.
    c = _cohort(n=4000, seed=5)
    h = c.horizon
    cox = CoxPH().fit(c)
    naive = NaiveClassifier().fit(c)
    cox_err = M.calibration_error(cox.survival(c.x, float(h)), c.time, c.event, h)
    naive_err = M.calibration_error(naive.survival(c.x, float(h)), c.time, c.event, h)
    assert naive_err > cox_err
