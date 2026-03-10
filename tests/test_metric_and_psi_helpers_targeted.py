"""Targeted tests for metric and PSI helper functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

import model_risk_validation_lab.monitoring_workflow as monitoring
import model_risk_validation_lab.validate_model as validate_model


def test_metric_helpers_return_expected_values_on_simple_ranked_example() -> None:
    """Simple ranked scores should produce strong discrimination metrics."""

    target = pd.Series([0, 0, 0, 1, 1, 1])
    predicted_pd = np.array([0.05, 0.10, 0.20, 0.80, 0.85, 0.95])

    auc = validate_model.compute_roc_auc(target, predicted_pd)
    ks = validate_model.compute_ks_statistic(target, predicted_pd)
    brier = validate_model.compute_brier_score(target, predicted_pd)

    assert auc > 0.95
    assert ks > 0.80
    assert 0.0 <= brier <= 1.0


def test_ks_helper_handles_single_class_without_error() -> None:
    """KS should safely return 0 when only one class is present."""

    target = pd.Series([0, 0, 0, 0])
    predicted_pd = np.array([0.10, 0.20, 0.30, 0.40])

    assert validate_model.compute_ks_statistic(target, predicted_pd) == 0.0


def test_calibration_table_counts_cover_all_records() -> None:
    """Calibration buckets should partition the full sample."""

    target = pd.Series([0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
    predicted_pd = np.array([0.05, 0.85, 0.20, 0.70, 0.30, 0.90, 0.10, 0.15, 0.65, 0.60])

    calibration = validate_model.build_calibration_table(target, predicted_pd, n_bins=5)

    assert not calibration.empty
    assert int(calibration["bucket_count"].sum()) == len(target)
    assert calibration["observed_default_rate"].between(0.0, 1.0).all()
    assert calibration["mean_predicted_pd"].between(0.0, 1.0).all()


def test_psi_increases_for_shifted_distribution_and_flag_thresholds_hold() -> None:
    """PSI should be near zero for identical samples and higher when shifted."""

    expected = pd.Series(np.linspace(0.0, 1.0, 500))
    identical = expected.copy()
    shifted = pd.Series(np.linspace(0.2, 1.2, 500))

    psi_same = monitoring.calculate_psi(expected, identical, bins=10)
    psi_shifted = monitoring.calculate_psi(expected, shifted, bins=10)

    assert psi_same < 0.01
    assert psi_shifted > psi_same
    assert monitoring.get_psi_flag(0.10) == "GREEN"
    assert monitoring.get_psi_flag(0.25) == "AMBER"
    assert monitoring.get_psi_flag(0.251) == "RED"
