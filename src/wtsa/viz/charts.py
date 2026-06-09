"""Six charts for the turbine survival arena. Palette 'Turbine Slate', unique here."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

from wtsa.data.generate import Cohort
from wtsa.models.survival import km_curve
from wtsa.types import ModelResult

_COLORS = ("#2E5266", "#6E8898", "#9FB1BC", "#D3B99F", "#C97B63", "#7D4F50")
_BG, _GRID, _ACCENT = "#F4F1EC", "#D8D2C7", "#C97B63"


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "figure.facecolor": _BG,
            "axes.facecolor": _BG,
            "savefig.facecolor": _BG,
            "axes.edgecolor": _GRID,
            "axes.grid": True,
            "grid.color": _GRID,
            "grid.alpha": 0.7,
            "axes.prop_cycle": cycler(color=list(_COLORS)),
            "font.size": 10,
            "axes.titlesize": 13,
        }
    )


def render_all(
    results: list[ModelResult],
    grid: np.ndarray,
    curves: dict[str, list[float]],
    cohort: Cohort,
    out: Path,
) -> None:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    names = [r.model.value for r in results]

    def bars(vals: list[float], title: str, ylabel: str, fname: str, accent: str) -> None:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        b = ax.bar(names, vals, color=_COLORS[: len(names)])
        pick = int(np.argmax(vals)) if accent == "max" else int(np.argmin(vals))
        b[pick].set_color(_ACCENT)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set(ylabel=ylabel, title=title)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)

    bars([r.concordance for r in results], "Concordance (C-index)", "C", "chart_1.png", "max")
    bars(
        [r.ibs for r in results],
        "Integrated Brier score (lower better)",
        "IBS",
        "chart_2.png",
        "min",
    )
    bars(
        [r.calibration_error for r in results],
        "Calibration error at horizon (lower better)",
        "|pred - KM|",
        "chart_3.png",
        "min",
    )
    bars([r.horizon_auc for r in results], "Failed-by-horizon AUC", "AUC", "chart_4.png", "max")

    # 5. predicted mean survival curves vs the Kaplan-Meier truth.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    kt, ks = km_curve(cohort.time, cohort.event)
    ax.step(kt, ks, where="post", color="black", lw=2.0, label="KM (truth)")
    for i, (name, c) in enumerate(curves.items()):
        ax.plot(grid, c, color=_COLORS[i], label=name)
    ax.set(xlabel="day", ylabel="mean survival", title="Predicted survival vs Kaplan-Meier")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "chart_5.png", dpi=130)
    plt.close(fig)

    # 6. censoring picture: how much of the cohort never failed in-study.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.hist(
        [cohort.time[cohort.event], cohort.time[~cohort.event]],
        bins=30,
        stacked=True,
        color=[_COLORS[4], _COLORS[1]],
        label=["failed (observed)", "censored (still running)"],
    )
    ax.set(
        xlabel="observed days", ylabel="turbines", title="Observed durations: failed vs censored"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_6.png", dpi=130)
    plt.close(fig)
