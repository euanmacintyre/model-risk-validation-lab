"""Validation metrics for model risk assessment of PD models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class ValidationMetrics:
    """Core binary model validation metrics."""

    auc: float
    gini: float
    brier_score: float
    ks_statistic: float
    default_rate: float


def calculate_ks_statistic(target: pd.Series, predicted_pd: np.ndarray) -> float:
    """Calculate the Kolmogorov-Smirnov statistic for binary outcomes."""

    target_array = np.asarray(target, dtype=int)
    score_array = np.asarray(predicted_pd, dtype=float)

    defaults = target_array.sum()
    non_defaults = target_array.shape[0] - defaults
    if defaults == 0 or non_defaults == 0:
        return 0.0

    order = np.argsort(score_array)
    sorted_target = target_array[order]

    cumulative_bad = np.cumsum(sorted_target) / defaults
    cumulative_good = np.cumsum(1 - sorted_target) / non_defaults
    return float(np.max(np.abs(cumulative_bad - cumulative_good)))


def evaluate_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> ValidationMetrics:
    """Evaluate a fitted PD model on holdout data."""

    predicted_pd = model.predict_proba(features)[:, 1]
    auc = float(roc_auc_score(target, predicted_pd))
    gini = 2.0 * auc - 1.0
    brier = float(brier_score_loss(target, predicted_pd))
    ks_value = calculate_ks_statistic(target, predicted_pd)
    default_rate = float(np.mean(target))

    return ValidationMetrics(
        auc=auc,
        gini=gini,
        brier_score=brier,
        ks_statistic=ks_value,
        default_rate=default_rate,
    )


def select_preferred_model(
    champion: ValidationMetrics,
    challenger: ValidationMetrics,
    auc_margin: float = 0.005,
    brier_tolerance: float = 0.005,
) -> str:
    """Select champion or challenger using a conservative decision rule.

    The challenger is selected only if it is materially better in AUC while not
    degrading calibration beyond a small tolerance.
    """

    challenger_is_better_auc = challenger.auc > champion.auc + auc_margin
    challenger_is_not_worse_calibration = challenger.brier_score <= (
        champion.brier_score + brier_tolerance
    )

    if challenger_is_better_auc and challenger_is_not_worse_calibration:
        return "challenger"
    return "champion"
