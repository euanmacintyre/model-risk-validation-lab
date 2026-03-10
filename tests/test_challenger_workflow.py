"""Tests for challenger training and champion comparison workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import model_risk_validation_lab.challenger_model_workflow as challenger_model


def _build_sample_uci_style_data(n_rows: int = 300, random_state: int = 17) -> pd.DataFrame:
    """Create a compact UCI-like dataset for offline tests."""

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
            "default_flag": rng.binomial(1, 0.25, size=n_rows),
        }
    )


def test_compare_models_on_same_holdout_returns_metrics() -> None:
    """Comparison metrics should include champion/challenger holdout statistics."""

    data = _build_sample_uci_style_data(n_rows=500)
    _, metrics = challenger_model.compare_models_on_same_holdout(data, test_size=0.2, random_state=21)

    assert set(metrics.keys()) >= {
        "train_rows",
        "test_rows",
        "champion",
        "challenger",
        "preferred_model_under_conservative_rule",
    }
    assert metrics["train_rows"] + metrics["test_rows"] == len(data)
    assert 0.0 <= metrics["champion"]["roc_auc"] <= 1.0
    assert 0.0 <= metrics["challenger"]["roc_auc"] <= 1.0
    assert len(metrics["champion"]["confusion_matrix"]) == 2
    assert len(metrics["challenger"]["confusion_matrix"]) == 2


def test_run_challenger_workflow_saves_outputs(tmp_path: Path) -> None:
    """Workflow should save challenger artefact and comparison metrics."""

    dataset = _build_sample_uci_style_data(n_rows=400, random_state=23)
    processed_path = tmp_path / "processed.csv"
    model_path = tmp_path / "challenger.pkl"
    metrics_path = tmp_path / "comparison.json"
    dataset.to_csv(processed_path, index=False)

    result = challenger_model.run_challenger_workflow(
        processed_data_path=processed_path,
        challenger_model_output_path=model_path,
        comparison_metrics_output_path=metrics_path,
        test_size=0.25,
        random_state=11,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert result["preferred_model_under_conservative_rule"] in {"champion", "challenger"}
