"""Tests for the stress testing workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import model_risk_validation_lab.stress_testing_workflow as stress_testing
import model_risk_validation_lab.train_model as train_model


def _build_sample_uci_style_data(n_rows: int = 500, random_state: int = 411) -> pd.DataFrame:
    """Create compact UCI-like data for stress-testing tests."""

    rng = np.random.default_rng(random_state)
    return pd.DataFrame(
        {
            "x1": rng.integers(10_000, 250_000, size=n_rows),
            "x2": rng.integers(1, 3, size=n_rows),
            "x3": rng.integers(1, 5, size=n_rows),
            "x4": rng.integers(1, 4, size=n_rows),
            "x5": rng.integers(21, 70, size=n_rows),
            "x6": rng.integers(-2, 4, size=n_rows),
            "x7": rng.integers(-2, 4, size=n_rows),
            "x8": rng.integers(-2, 4, size=n_rows),
            "x9": rng.integers(-2, 4, size=n_rows),
            "x10": rng.integers(-2, 4, size=n_rows),
            "x11": rng.integers(-2, 4, size=n_rows),
            "x12": rng.integers(0, 120_000, size=n_rows),
            "x13": rng.integers(0, 120_000, size=n_rows),
            "x14": rng.integers(0, 120_000, size=n_rows),
            "x15": rng.integers(0, 120_000, size=n_rows),
            "x16": rng.integers(0, 120_000, size=n_rows),
            "x17": rng.integers(0, 120_000, size=n_rows),
            "x18": rng.integers(0, 60_000, size=n_rows),
            "x19": rng.integers(0, 60_000, size=n_rows),
            "x20": rng.integers(0, 60_000, size=n_rows),
            "x21": rng.integers(0, 60_000, size=n_rows),
            "x22": rng.integers(0, 60_000, size=n_rows),
            "x23": rng.integers(0, 60_000, size=n_rows),
            "default_flag": rng.binomial(1, 0.23, size=n_rows),
        }
    )


def test_load_stress_scenarios_has_three_required_names() -> None:
    """Stress config should contain required scenario names."""

    scenarios = stress_testing.load_stress_scenarios("configs/stress_scenarios.yaml")
    names = {scenario.name for scenario in scenarios}
    assert names == {"mild_recession", "severe_recession", "consumer_leverage_shock"}


def test_run_stress_testing_saves_outputs(tmp_path: Path) -> None:
    """Stress workflow should produce metrics and figure artefacts."""

    data = _build_sample_uci_style_data()
    processed_path = tmp_path / "processed.csv"
    model_path = tmp_path / "champion.pkl"
    metrics_path = tmp_path / "stress_metrics.json"
    table_path = tmp_path / "stress_table.csv"
    pd_chart = tmp_path / "figures" / "pd_rates.png"
    score_chart = tmp_path / "figures" / "score_dist.png"
    data.to_csv(processed_path, index=False)

    train_model.run_training(
        processed_data_path=processed_path,
        model_output_path=model_path,
        metrics_output_path=tmp_path / "champion_metrics.json",
        test_size=0.25,
        random_state=14,
    )

    payload = stress_testing.run_stress_testing(
        config_path="configs/stress_scenarios.yaml",
        processed_data_path=processed_path,
        model_path=model_path,
        n_samples=250,
        random_state=15,
        metrics_output_path=metrics_path,
        table_output_path=table_path,
        pd_rate_figure_path=pd_chart,
        score_distribution_figure_path=score_chart,
    )

    assert metrics_path.exists()
    assert table_path.exists()
    assert pd_chart.exists()
    assert score_chart.exists()
    assert len(payload["results"]) == 4  # Baseline + three scenarios
    labels = [row["label"] for row in payload["results"]]
    assert "Mild Recession" in labels
    assert "Severe Recession" in labels
    assert "Consumer Leverage Shock" in labels
