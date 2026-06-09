"""Survival metrics: concordance, IPCW integrated Brier score, calibration, AUC."""

from __future__ import annotations

import numpy as np

from wtsa.models.survival import km_curve


def concordance_index(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C on right-censored data. Higher risk should mean earlier failure.

    A comparable pair is one where turbine i failed strictly before turbine j was
    last seen. Concordant if i carries the higher risk; ties count a half.
    """
    concordant = tied = total = 0.0
    ev_idx = np.flatnonzero(event)
    for i in ev_idx:
        comparable = time > time[i]
        m = int(comparable.sum())
        if m == 0:
            continue
        rj = risk[comparable]
        concordant += float((risk[i] > rj).sum())
        tied += float((risk[i] == rj).sum())
        total += m
    if total == 0:
        return 0.5
    return (concordant + 0.5 * tied) / total


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUC with tie-averaged ranks; label 1 should score higher."""
    pos = int(label.sum())
    neg = int((1 - label).sum())
    if pos == 0 or neg == 0:
        return 0.5
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg = (csum - counts + csum + 1) / 2.0
    ranks = avg[inv]
    u = ranks[label == 1].sum() - pos * (pos + 1) / 2.0
    return float(u / (pos * neg))


def horizon_auc(risk: np.ndarray, time: np.ndarray, event: np.ndarray, horizon: int) -> float:
    """AUC for failed-by-horizon, on turbines whose horizon status is known.

    Failures before the horizon are positives; turbines observed all the way to the
    horizon are negatives. Turbines censored early have unknown status and are
    dropped from this metric only.
    """
    failed = event & (time <= horizon)
    survived = time >= horizon
    keep = failed | survived
    return _auc(risk[keep], failed[keep].astype(int))


def integrated_brier_score(
    surv_fn: np.ndarray,
    grid: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
) -> float:
    """IPCW integrated Brier score over ``grid``. ``surv_fn`` is [len(grid), n].

    Inverse-probability-of-censoring weights come from a Kaplan-Meier estimate of
    the censoring distribution, so censored observations contribute without bias.
    """
    ct, cs = km_curve(time, (~event.astype(bool)).astype(int) * 1)  # KM of the censoring times

    # right-continuous censoring survival G(.), floored to avoid divide-by-zero.
    def g_at(q: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(ct, q, side="right") - 1
        out = np.ones_like(q, dtype=float)
        valid = idx >= 0
        out[valid] = cs[idx[valid]]
        clipped: np.ndarray = np.clip(out, 1e-3, 1.0)
        return clipped

    g_ti = g_at(time)
    bs = np.empty(grid.size)
    for k, t in enumerate(grid):
        s = surv_fn[k]
        before = (time <= t) & event.astype(bool)
        after = time > t
        g_t = float(np.clip(g_at(np.array([t]))[0], 1e-3, 1.0))
        term = np.zeros(time.size)
        term[before] = (s[before] ** 2) / g_ti[before]
        term[after] = ((1.0 - s[after]) ** 2) / g_t
        bs[k] = float(term.mean())
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


def calibration_error(
    surv_at_h: np.ndarray, time: np.ndarray, event: np.ndarray, horizon: int
) -> float:
    """|mean predicted survival at horizon - Kaplan-Meier survival at horizon|."""
    ct, cs = km_curve(time, event)
    idx = int(np.searchsorted(ct, horizon, side="right") - 1)
    observed = float(cs[idx]) if idx >= 0 else 1.0
    return abs(float(surv_at_h.mean()) - observed)
