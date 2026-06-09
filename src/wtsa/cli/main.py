"""Typer CLI: ``wtsa info`` and ``wtsa bench``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from wtsa.runner import run
from wtsa.types import DataSpec

app = typer.Typer(add_completion=False, help="Wind-turbine survival-analysis benchmark.")
console = Console()


@app.command()
def info() -> None:
    spec = DataSpec()
    console.print(f"[bold]Turbines:[/bold] {spec.n_turbines:,}  Horizon: {spec.horizon} days")
    console.print(f"Weibull shape: {spec.weibull_shape} (>1 = wear-out)  seed: {spec.seed}")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_turbines: int = typer.Option(6000),
    seed: int = typer.Option(40519),
) -> None:
    spec = DataSpec(n_turbines=n_turbines, seed=seed)
    summary = run(out_dir, spec)
    table = Table(
        title=f"Turbine survival arena — {summary['total_turbine_days']:,} turbine-days, "
        f"event rate {cast('float', summary['event_rate']):.2f}"
    )
    for col in ("model", "C-index", "IBS", "calib err", "horizon AUC", "censored?", "n_train"):
        table.add_column(col)
    for r in cast("list[dict[str, Any]]", summary["results"]):
        table.add_row(
            r["model"],
            f"{r['concordance']:.3f}",
            f"{r['ibs']:.3f}",
            f"{r['calibration_error']:.3f}",
            f"{r['horizon_auc']:.3f}",
            "yes" if r["uses_censored"] else "no",
            f"{r['n_train']:,}",
        )
    console.print(table)


if __name__ == "__main__":
    app()
