"""Tests for monitoring workflow on shifted real-data-derived samples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import model_risk_validation_lab.monitoring_workflow as monitoring
import model_risk_validation_lab.train_model as train_model


def _build_sample_uci_style_data(n_rows: int = 500, random_state: int = 303) -> pd.DataFrame:
    """Create a compact UCI-like dataset for monitoring tests."""

    rng = np.random.default_rng(random_state)
    return pd.DataFrame(
        {
            "limit_bal": rng.integers(10_000, 250_000, size=n_rows),
            "sex": rng.integers(1, 3, size=n_rows),
            "education": rng.integers(1, 5, size=n_rows),
            "marriage": rng.integers(1, 4, size=n_rows),
            "age": rng.integers(21, 70, size=n_rows),
            "pay_0": rng.integers(-2, 4, size=n_rows),
            "pay_2": rng.integers(-2, 4, size=n_rows),
            "pay_3": rng.integers(-2, 4, size=n_rows),
            "pay_4": rng.integers(-2, 4, size=n_rows),
            "pay_5": rng.integers(-2, 4, size=n_rows),
            "pay_6": rng.integers(-2, 4, size=n_rows),
            "bill_amt1": rng.integers(0, 120_000, size=n_rows),
            "bill_amt2": rng.integers(0, 120_000, size=n_rows),
            "bill_amt3": rng.integers(0, 120_000, size=n_rows),
            "bill_amt4": rng.integers(0, 120_000, size=n_rows),
            "bill_amt5": rng.integers(0, 120_000, size=n_rows),
            "bill_amt6": rng.integers(0, 120_000, size=n_rows),
            "pay_amt1": rng.integers(0, 60_000, size=n_rows),
            "pay_amt2": rng.integers(0, 60_000, size=n_rows),
            "pay_amt3": rng.integers(0, 60_000, size=n_rows),
            "pay_amt4": rng.integers(0, 60_000, size=n_rows),
            "pay_amt5": rng.integers(0, 60_000, size=n_rows),
            "pay_amt6": rng.integers(0, 60_000, size=n_rows),
            "default_flag": rng.binomial(1, 0.24, size=n_rows),
        }
    )


def test_calculate_psi_and_flag_thresholds() -> None:
    """PSI helper should return low value for similar populations."""

    expected = pd.Series([1, 2, 3, 4, 5, 6])
    actual = pd.Series([1, 2, 3, 4, 5, 6])
    psi = monitoring.calculate_psi(expected, actual, bins=3)

    assert psi <= 0.10
    assert monitoring.get_psi_flag(psi) == "GREEN"
    assert monitoring.get_psi_flag(0.15) == "AMBER"
    assert monitoring.get_psi_flag(0.30) == "RED"


def test_run_monitoring_saves_metrics_and_figures(tmp_path: Path) -> None:
    """Monitoring workflow should save JSON metrics, table, and simple charts."""

    data = _build_sample_uci_style_data()
    processed_path = tmp_path / "processed.csv"
    model_path = tmp_path / "champion.pkl"
    metrics_path = tmp_path / "monitoring_metrics.json"
    table_path = tmp_path / "monitoring_table.csv"
    psi_figure = tmp_path / "figures" / "psi.png"
    score_figure = tmp_path / "figures" / "score.png"
    data.to_csv(processed_path, index=False)

    train_model.run_training(
        processed_data_path=processed_path,
        model_output_path=model_path,
        metrics_output_path=tmp_path / "champion_metrics.json",
        test_size=0.25,
        random_state=9,
    )

    payload = monitoring.run_monitoring(
        processed_data_path=processed_path,
        model_path=model_path,
        scenario="recession_like",
        n_samples=250,
        random_state=10,
        metrics_output_path=metrics_path,
        summary_table_output_path=table_path,
        psi_figure_path=psi_figure,
        score_figure_path=score_figure,
    )

    assert metrics_path.exists()
    assert table_path.exists()
    assert psi_figure.exists()
    assert score_figure.exists()
    assert payload["summary_metrics"]["overall_status"] in {"GREEN", "AMBER", "RED"}
    assert "score_psi" in payload["summary_metrics"]
