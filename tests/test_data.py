"""Tests for the turbine cohort generator."""

from __future__ import annotations

import numpy as np

from wtsa.data.generate import generate
from wtsa.types import DataSpec


def test_shapes() -> None:
    c = generate(DataSpec(n_turbines=800))
    assert c.x.shape == (800, 4)
    assert c.time.shape == (800,)
    assert c.event.shape == (800,)
    assert c.event.dtype == bool


def test_determinism() -> None:
    a = generate(DataSpec(n_turbines=500, seed=7))
    b = generate(DataSpec(n_turbines=500, seed=7))
    assert np.allclose(a.time, b.time)
    assert np.array_equal(a.event, b.event)


def test_observed_never_exceeds_horizon() -> None:
    c = generate(DataSpec(n_turbines=1000, horizon=160))
    assert c.time.max() <= 160 + 1e-6


def test_censored_observed_at_or_before_true() -> None:
    c = generate(DataSpec(n_turbines=1000))
    # an observed failure equals the true time; a censored row is observed earlier.
    assert np.all(c.time[c.event] <= c.true_time[c.event] + 1e-6)
    assert np.all(c.time[~c.event] <= c.true_time[~c.event] + 1e-6)


def test_heavy_censoring_regime() -> None:
    c = generate(DataSpec())
    # the default regime is majority-censored, like real fleet-reliability data.
    assert c.event.mean() < 0.45
    assert c.total_turbine_days > 500_000


def test_worse_condition_fails_sooner() -> None:
    c = generate(DataSpec(n_turbines=4000, seed=3))
    # higher vibration (column 1) should correlate with earlier true failure.
    corr = np.corrcoef(c.x[:, 1], c.true_time)[0, 1]
    assert corr < -0.1
