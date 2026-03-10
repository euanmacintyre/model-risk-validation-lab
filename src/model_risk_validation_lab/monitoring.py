"""Monitoring utilities for post-deployment PD model oversight."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MonitoringSummary:
    """Summary of portfolio drift and outcome monitoring metrics."""

    feature_psi: dict[str, float]
    mean_psi: float
    baseline_default_rate: float
    current_default_rate: float
    default_rate_change: float


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index for one numeric feature."""

    expected_values = expected.dropna().to_numpy(dtype=float)
    actual_values = actual.dropna().to_numpy(dtype=float)

    if expected_values.size == 0 or actual_values.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    breakpoints = np.quantile(expected_values, quantiles)
    breakpoints = np.unique(breakpoints)
    if breakpoints.size < 2:
        return 0.0

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts, _ = np.histogram(expected_values, bins=breakpoints)
    actual_counts, _ = np.histogram(actual_values, bins=breakpoints)

    expected_dist = expected_counts / max(expected_counts.sum(), 1)
    actual_dist = actual_counts / max(actual_counts.sum(), 1)

    floor = 1e-6
    expected_dist = np.clip(expected_dist, floor, None)
    actual_dist = np.clip(actual_dist, floor, None)

    psi_value = np.sum((actual_dist - expected_dist) * np.log(actual_dist / expected_dist))
    return float(psi_value)


def monitor_population(
    baseline_data: pd.DataFrame,
    current_data: pd.DataFrame,
    target_column: str = "default_flag",
) -> MonitoringSummary:
    """Produce a simple monitoring summary for a baseline vs current sample."""

    numeric_columns = [
        column
        for column in baseline_data.columns
        if column != target_column and pd.api.types.is_numeric_dtype(baseline_data[column])
    ]

    psi_by_feature = {
        column: calculate_psi(baseline_data[column], current_data[column])
        for column in numeric_columns
        if column in current_data.columns
    }
    mean_psi = float(np.mean(list(psi_by_feature.values()))) if psi_by_feature else 0.0

    baseline_default_rate = float(baseline_data[target_column].mean())
    current_default_rate = float(current_data[target_column].mean())
    default_rate_change = current_default_rate - baseline_default_rate

    return MonitoringSummary(
        feature_psi=psi_by_feature,
        mean_psi=mean_psi,
        baseline_default_rate=baseline_default_rate,
        current_default_rate=current_default_rate,
        default_rate_change=default_rate_change,
    )
