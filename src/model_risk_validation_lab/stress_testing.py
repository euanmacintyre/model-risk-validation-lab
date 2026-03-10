"""Stress testing helpers for retail credit PD models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class StressScenario:
    """Simple deterministic feature shocks for stress testing."""

    name: str
    income_multiplier: float = 1.0
    utilization_shift: float = 0.0
    dti_shift: float = 0.0
    delinquency_shift: int = 0


def apply_stress_scenario(data: pd.DataFrame, scenario: StressScenario) -> pd.DataFrame:
    """Apply one scenario shock to a feature matrix."""

    stressed = data.copy()

    if "annual_income" in stressed.columns:
        stressed["annual_income"] = (stressed["annual_income"] * scenario.income_multiplier).clip(lower=0)
    if "credit_utilization" in stressed.columns:
        stressed["credit_utilization"] = (
            stressed["credit_utilization"] + scenario.utilization_shift
        ).clip(0.0, 0.99)
    if "debt_to_income" in stressed.columns:
        stressed["debt_to_income"] = (stressed["debt_to_income"] + scenario.dti_shift).clip(0.0, 0.99)
    if "delinquencies_12m" in stressed.columns:
        stressed["delinquencies_12m"] = (
            stressed["delinquencies_12m"] + scenario.delinquency_shift
        ).clip(lower=0)

    return stressed


def run_stress_test(model: Pipeline, features: pd.DataFrame, scenarios: Sequence[StressScenario]) -> pd.DataFrame:
    """Run a baseline plus stressed PD projection across scenarios."""

    baseline_pd = float(model.predict_proba(features)[:, 1].mean())
    results: list[dict[str, float | str]] = [
        {"scenario": "Baseline", "mean_predicted_pd": baseline_pd, "pd_uplift_vs_base": 0.0}
    ]

    for scenario in scenarios:
        stressed_features = apply_stress_scenario(features, scenario)
        stressed_pd = float(model.predict_proba(stressed_features)[:, 1].mean())
        results.append(
            {
                "scenario": scenario.name,
                "mean_predicted_pd": stressed_pd,
                "pd_uplift_vs_base": stressed_pd - baseline_pd,
            }
        )

    return pd.DataFrame(results)
