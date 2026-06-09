"""Typed specs and results for the turbine survival-analysis benchmark."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Model(StrEnum):
    KAPLAN_MEIER = "kaplan_meier"
    COX_PH = "cox_ph"
    WEIBULL_AFT = "weibull_aft"
    NAIVE_CLASSIFIER = "naive_classifier"


class DataSpec(BaseModel):
    n_turbines: int = Field(default=5400, ge=100)
    horizon: int = Field(default=160, ge=10)  # administrative censoring day (study end)
    dropout_rate: float = Field(
        default=0.22, ge=0.0, le=0.9
    )  # random (non-administrative) censoring
    weibull_shape: float = Field(default=1.7, gt=0.0)  # >1 => wear-out (increasing hazard)
    base_scale: float = Field(default=340.0, gt=0.0)  # baseline Weibull scale in days
    seed: int = Field(default=40519)

    # covariate effect sizes on log-time (AFT): negative shortens life.
    beta_age: float = Field(default=-0.45)
    beta_vibration: float = Field(default=-0.60)
    beta_temp: float = Field(default=-0.30)
    beta_load: float = Field(default=-0.25)


class ModelResult(BaseModel):
    model: Model
    concordance: float  # Harrell's C on the full censored cohort; 0.5 = no discrimination
    ibs: float  # integrated Brier score over [0, horizon]; lower is better
    calibration_error: float  # |predicted - observed| survival at horizon
    horizon_auc: float  # AUC for failed-by-horizon, scored on the FULL cohort
    uses_censored: bool  # whether the model used the censored observations
    n_train: int  # rows the model actually trained on (naive drops censored)
