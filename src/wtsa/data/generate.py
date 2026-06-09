"""Deterministic generator of wind-turbine survival data.

Each turbine has four standardized condition covariates (age, vibration, gearbox
temperature, load factor). A true time-to-failure is drawn from a Weibull whose
scale is accelerated by the covariates (an accelerated-failure-time model): worse
condition shortens life. Observation ends at an administrative horizon (study end)
and a fraction of turbines drop out early for unrelated reasons, so the data is
right-censored exactly the way real fleet-reliability data is. The whole point of
the bench is that most turbines are still running when observation ends -- the
censored majority -- and how a model treats them decides whether it is any good.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wtsa.types import DataSpec


@dataclass
class Cohort:
    x: np.ndarray  # [n, 4] standardized covariates: age, vibration, temp, load
    time: np.ndarray  # [n] observed duration in days = min(true failure, censoring)
    event: np.ndarray  # [n] bool: True if failure observed, False if right-censored
    true_time: np.ndarray  # [n] latent uncensored failure time (for diagnostics only)
    horizon: int

    @property
    def total_turbine_days(self) -> int:
        return int(self.time.sum())


def generate(spec: DataSpec) -> Cohort:
    rng = np.random.default_rng(spec.seed)
    n = spec.n_turbines

    age = rng.normal(0.0, 1.0, n)
    vibration = rng.normal(0.0, 1.0, n)
    temp = 0.3 * vibration + rng.normal(0.0, 1.0, n)  # temp partly tracks vibration
    load = rng.normal(0.0, 1.0, n)
    x = np.column_stack([age, vibration, temp, load])
    x = (x - x.mean(axis=0)) / x.std(axis=0)

    # AFT: log scale shifts with covariates; negative betas shorten the scale.
    lin = (
        spec.beta_age * x[:, 0]
        + spec.beta_vibration * x[:, 1]
        + spec.beta_temp * x[:, 2]
        + spec.beta_load * x[:, 3]
    )
    scale = spec.base_scale * np.exp(lin)
    # Weibull: T = scale * (-ln U)^(1/shape)
    u = rng.random(n)
    true_time = scale * (-np.log(u)) ** (1.0 / spec.weibull_shape)

    # random (non-administrative) censoring: some turbines leave the study early.
    drop = rng.random(n) < spec.dropout_rate
    drop_time = rng.uniform(1.0, spec.horizon, n)
    censor_time = np.where(drop, drop_time, float(spec.horizon))
    censor_time = np.minimum(censor_time, float(spec.horizon))

    observed = np.minimum(true_time, censor_time)
    event = true_time <= censor_time

    return Cohort(
        x=x,
        time=observed,
        event=event,
        true_time=true_time,
        horizon=spec.horizon,
    )
