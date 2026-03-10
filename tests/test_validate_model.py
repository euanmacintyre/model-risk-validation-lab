"""Tests for independent-style validation workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import model_risk_validation_lab.challenger_model_workflow as challenger_model
import model_risk_validation_lab.train_model as train_model
import model_risk_validation_lab.validate_model as validate_model


def _build_sample_uci_style_data(n_rows: int = 300, random_state: int = 31) -> pd.DataFrame:
    """Create a compact UCI-like dataset for validation tests."""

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


def test_validation_metric_functions_work() -> None:
    """Core validation metric utilities should return bounded values."""

    target = pd.Series([0, 0, 0, 1, 1, 1])
    predicted_pd = np.array([0.10, 0.20, 0.30, 0.60, 0.70, 0.80])

    roc_auc = validate_model.compute_roc_auc(target, predicted_pd)
    ks_stat = validate_model.compute_ks_statistic(target, predicted_pd)
    brier = validate_model.compute_brier_score(target, predicted_pd)
    calibration = validate_model.build_calibration_table(target, predicted_pd, n_bins=3)
    distribution = validate_model.review_score_distribution(target, predicted_pd)

    assert 0.0 <= roc_auc <= 1.0
    assert 0.0 <= ks_stat <= 1.0
    assert 0.0 <= brier <= 1.0
    assert not calibration.empty
    assert "separation_gap" in distribution


def test_data_integrity_checks_identify_basic_issues() -> None:
    """Integrity checks should flag target and missingness issues."""

    broken_data = pd.DataFrame(
        {
            "feature_a": [1.0, np.nan, 3.0],
            "default_flag": [0, 2, 1],
        }
    )
    checks = validate_model.run_data_integrity_checks(broken_data)
    status_by_check = {check["check"]: check["status"] for check in checks}

    assert status_by_check["Target column present"] == "GREEN"
    assert status_by_check["Target binary validation"] == "RED"


def test_run_independent_validation_saves_outputs(tmp_path: Path) -> None:
    """Validation workflow should save summary, tables, report, and figures."""

    dataset = _build_sample_uci_style_data(n_rows=450)
    processed_path = tmp_path / "processed.csv"
    champion_model_path = tmp_path / "champion.pkl"
    challenger_model_path = tmp_path / "challenger.pkl"
    champion_metrics_path = tmp_path / "champion_metrics.json"
    comparison_metrics_path = tmp_path / "comparison_metrics.json"
    summary_path = tmp_path / "validation_summary.json"
    calibration_path = tmp_path / "calibration_table.csv"
    sensitivity_path = tmp_path / "sensitivity.csv"
    report_path = tmp_path / "validation_report.md"
    figures_dir = tmp_path / "reports" / "figures"
    dataset.to_csv(processed_path, index=False)

    train_model.run_training(
        processed_data_path=processed_path,
        model_output_path=champion_model_path,
        metrics_output_path=champion_metrics_path,
        test_size=0.25,
        random_state=19,
    )
    challenger_model.run_challenger_workflow(
        processed_data_path=processed_path,
        challenger_model_output_path=challenger_model_path,
        comparison_metrics_output_path=comparison_metrics_path,
        test_size=0.25,
        random_state=19,
    )

    summary = validate_model.run_independent_validation(
        processed_data_path=processed_path,
        champion_model_path=champion_model_path,
        challenger_model_path=challenger_model_path,
        test_size=0.25,
        random_state=19,
        summary_output_path=summary_path,
        calibration_output_path=calibration_path,
        sensitivity_output_path=sensitivity_path,
        report_output_path=report_path,
        figures_dir=figures_dir,
    )

    assert summary_path.exists()
    assert calibration_path.exists()
    assert sensitivity_path.exists()
    assert report_path.exists()
    assert (figures_dir / "validation_roc_curve.png").exists()
    assert (figures_dir / "validation_calibration_curve.png").exists()
    assert (figures_dir / "validation_score_distribution.png").exists()
    assert summary["overall_status"] in {"GREEN", "AMBER", "RED"}
