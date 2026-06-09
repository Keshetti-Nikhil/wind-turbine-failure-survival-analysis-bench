"""Four survival models implemented from scratch in NumPy.

Each model exposes ``risk_score`` (higher = expected to fail sooner; used for
concordance) and ``survival`` (predicted P(survive past t); used for Brier and
calibration). The contrast the bench is built around:

- kaplan_meier   -- population curve, no covariates. Cannot rank turbines.
- cox_ph         -- semiparametric proportional hazards; uses the censored rows.
- weibull_aft    -- parametric accelerated-failure-time; uses the censored rows.
- naive_classifier -- logistic regression that labels every censored turbine a
  non-failure and ignores time. The standard mistake; it throws away the fact
  that a censored turbine simply has not failed *yet*.
"""

from __future__ import annotations

import numpy as np

from wtsa.data.generate import Cohort


def km_curve(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate. Returns (sorted event times, survival at those times)."""
    order = np.argsort(time, kind="mergesort")
    t, e = time[order], event[order]
    uniq = np.unique(t[e])
    surv = np.ones(uniq.size)
    s = 1.0
    for i, ti in enumerate(uniq):
        at_risk = int((t >= ti).sum())
        d = int(((t == ti) & e).sum())
        if at_risk > 0:
            s *= 1.0 - d / at_risk
        surv[i] = s
    return uniq, surv


def _step_eval(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Right-continuous step function: value at the largest event time <= query."""
    idx = np.searchsorted(times, query, side="right") - 1
    out = np.ones_like(query, dtype=float)
    valid = idx >= 0
    out[valid] = values[idx[valid]]
    return out


class KaplanMeier:
    uses_censored = True

    def fit(self, c: Cohort) -> KaplanMeier:
        self._t, self._s = km_curve(c.time, c.event)
        self._n = c.x.shape[0]
        return self

    def risk_score(self, x: np.ndarray) -> np.ndarray:
        # no covariates: every turbine gets the same risk, so it cannot discriminate.
        return np.zeros(x.shape[0])

    def survival(self, x: np.ndarray, t: float) -> np.ndarray:
        s = float(_step_eval(self._t, self._s, np.array([t]))[0])
        return np.full(x.shape[0], s)


class CoxPH:
    uses_censored = True

    def __init__(self, lr: float = 0.5, iters: int = 300) -> None:
        self.lr, self.iters = lr, iters

    def fit(self, c: Cohort) -> CoxPH:
        x, t, e = c.x, c.time, c.event
        order = np.argsort(-t, kind="mergesort")  # descending time => cumulative risk set
        xo, eo = x[order], e[order]
        beta = np.zeros(x.shape[1])
        for _ in range(self.iters):
            eta = xo @ beta
            w = np.exp(eta - eta.max())
            cum_w = np.cumsum(w)
            cum_wx = np.cumsum(w[:, None] * xo, axis=0)
            mean_x = cum_wx / cum_w[:, None]
            grad = ((xo - mean_x) * eo[:, None]).sum(axis=0)
            beta += self.lr * grad / max(1, int(eo.sum()))
        self.beta = beta
        # Breslow baseline cumulative hazard on the original (ascending) order.
        self._baseline(x, t, e)
        return self

    def _baseline(self, x: np.ndarray, t: np.ndarray, e: np.ndarray) -> None:
        eta = x @ self.beta
        w = np.exp(eta)
        uniq = np.unique(t[e])
        h0 = np.zeros(uniq.size)
        for i, ti in enumerate(uniq):
            d = int(((t == ti) & e).sum())
            risk = float(w[t >= ti].sum())
            h0[i] = d / risk if risk > 0 else 0.0
        self._times = uniq
        self._cumhaz = np.cumsum(h0)

    def risk_score(self, x: np.ndarray) -> np.ndarray:
        return x @ self.beta

    def survival(self, x: np.ndarray, t: float) -> np.ndarray:
        h0 = float(_step_eval(self._times, self._cumhaz, np.array([t]))[0])
        return np.exp(-h0 * np.exp(x @ self.beta))


class WeibullAFT:
    uses_censored = True

    def __init__(self, lr: float = 0.05, iters: int = 600) -> None:
        self.lr, self.iters = lr, iters

    def fit(self, c: Cohort) -> WeibullAFT:
        x, t, e = c.x, np.maximum(c.time, 1e-3), c.event.astype(float)
        n, p = x.shape
        mu = np.log(np.median(t))
        gamma = np.zeros(p)
        logk = 0.0
        for _ in range(self.iters):
            k = np.exp(logk)
            lp = mu + x @ gamma
            z = (np.log(t) - lp) * k  # = log((t/scale)^k)
            r = np.exp(z)  # (t/scale)^k
            # d loglik / d lp = k (r - e)
            dlp = k * (r - e)
            g_mu = dlp.sum()
            g_gamma = x.T @ dlp
            # d loglik / d logk = sum e (1 + z) - r z
            g_logk = float((e * (1.0 + z) - r * z).sum())
            mu += self.lr * g_mu / n
            gamma += self.lr * g_gamma / n
            logk += self.lr * g_logk / n
            logk = float(np.clip(logk, -2.0, 2.0))
        self.mu, self.gamma, self.k = mu, gamma, float(np.exp(logk))
        return self

    def _scale(self, x: np.ndarray) -> np.ndarray:
        scale: np.ndarray = np.exp(self.mu + x @ self.gamma)
        return scale

    def risk_score(self, x: np.ndarray) -> np.ndarray:
        # shorter predicted scale => higher risk.
        lp: np.ndarray = self.mu + x @ self.gamma
        return -lp

    def survival(self, x: np.ndarray, t: float) -> np.ndarray:
        scale = self._scale(x)
        return np.exp(-((t / scale) ** self.k))


class NaiveClassifier:
    """Logistic regression on covariates predicting the observed event indicator.

    The mistake: it labels every censored turbine a 0 (non-failure) and ignores
    *when* failures happened. Censoring hides failures, so the observed event rate
    understates the true failure-by-horizon rate, and the model is biased low.
    """

    uses_censored = False

    def __init__(self, lr: float = 0.3, iters: int = 500) -> None:
        self.lr, self.iters = lr, iters

    def fit(self, c: Cohort) -> NaiveClassifier:
        x = np.column_stack([np.ones(c.x.shape[0]), c.x])
        y = c.event.astype(float)  # censored -> 0, the corrupting assumption
        w = np.zeros(x.shape[1])
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-(x @ w)))
            w += self.lr * x.T @ (y - p) / x.shape[0]
        self.w = w
        self._horizon = float(c.horizon)
        self.n_train = int(c.event.sum())  # informative failures it actually saw
        return self

    def _prob(self, x: np.ndarray) -> np.ndarray:
        xb = np.column_stack([np.ones(x.shape[0]), x])
        return 1.0 / (1.0 + np.exp(-(xb @ self.w)))

    def risk_score(self, x: np.ndarray) -> np.ndarray:
        return self._prob(x)

    def survival(self, x: np.ndarray, t: float) -> np.ndarray:
        # no time model: linearly ramp the failure probability to the horizon.
        p = self._prob(x)
        frac = min(1.0, t / self._horizon)
        return np.clip(1.0 - p * frac, 0.0, 1.0)
