"""End-to-end smoke test for the runner."""

from __future__ import annotations

import json
from pathlib import Path

from wtsa.runner import run
from wtsa.types import DataSpec


def test_run_writes_summary_and_figures(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "latest"
    run(out, DataSpec(n_turbines=1500))
    assert (out / "summary.json").exists()
    data = json.loads((out / "summary.json").read_text())
    assert len(data["results"]) == 4
    assert data["total_turbine_days"] > 0
    figs = list((tmp_path / "results" / "figures").glob("chart_*.png"))
    assert len(figs) == 6


def test_covariate_models_beat_kaplan_meier(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    summary = run(tmp_path / "r", DataSpec(n_turbines=3000))
    by_model = {r["model"]: r for r in summary["results"]}
    assert by_model["cox_ph"]["concordance"] > by_model["kaplan_meier"]["concordance"] + 0.2
    # the naive classifier ranks as well as Cox but is worse calibrated.
    assert (
        by_model["naive_classifier"]["calibration_error"] > by_model["cox_ph"]["calibration_error"]
    )
