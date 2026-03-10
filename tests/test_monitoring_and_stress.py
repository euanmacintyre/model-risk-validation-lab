"""Tests for monitoring and stress testing modules."""

from __future__ import annotations

import numpy as np

from model_risk_validation_lab.champion_model import fit_champion_model
from model_risk_validation_lab.data_generation import DataGenerationConfig, generate_synthetic_credit_data
from model_risk_validation_lab.monitoring import monitor_population
from model_risk_validation_lab.preprocessing import (
    build_numeric_preprocessor,
    split_features_target,
    split_train_test,
)
from model_risk_validation_lab.stress_testing import StressScenario, run_stress_test


def test_monitor_population_detects_distribution_shift() -> None:
    """Mean PSI should increase when key risk features are shifted."""

    baseline = generate_synthetic_credit_data(DataGenerationConfig(n_samples=2_500, random_state=1))
    current = baseline.copy()
    current["annual_income"] = current["annual_income"] * 0.80
    current["debt_to_income"] = np.clip(current["debt_to_income"] + 0.08, 0.0, 0.99)

    summary = monitor_population(baseline, current)

    assert summary.feature_psi["annual_income"] > 0.05
    assert summary.mean_psi > 0.02


def test_stress_test_increases_pd_under_severe_scenario() -> None:
    """A severe scenario should raise average predicted PD against baseline."""

    data = generate_synthetic_credit_data(DataGenerationConfig(n_samples=3_000, random_state=3))
    features, target = split_features_target(data)
    x_train, x_test, y_train, _ = split_train_test(features, target, test_size=0.25, random_state=3)

    preprocessor = build_numeric_preprocessor(x_train.columns.tolist())
    champion_model = fit_champion_model(x_train, y_train, preprocessor)

    scenarios = [
        StressScenario(
            name="Moderate slowdown",
            income_multiplier=0.95,
            utilization_shift=0.03,
            dti_shift=0.03,
            delinquency_shift=1,
        ),
        StressScenario(
            name="Severe downturn",
            income_multiplier=0.85,
            utilization_shift=0.08,
            dti_shift=0.08,
            delinquency_shift=2,
        ),
    ]

    results = run_stress_test(champion_model, x_test, scenarios)

    baseline_pd = float(results.loc[results["scenario"] == "Baseline", "mean_predicted_pd"].iloc[0])
    severe_pd = float(results.loc[results["scenario"] == "Severe downturn", "mean_predicted_pd"].iloc[0])

    assert len(results) == 3
    assert severe_pd > baseline_pd
