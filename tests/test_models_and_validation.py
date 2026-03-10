"""Tests for preprocessing, model fitting, and validation metrics."""

from __future__ import annotations

from model_risk_validation_lab.challenger_model import fit_challenger_model
from model_risk_validation_lab.champion_model import fit_champion_model
from model_risk_validation_lab.data_generation import DataGenerationConfig, generate_synthetic_credit_data
from model_risk_validation_lab.preprocessing import (
    build_numeric_preprocessor,
    split_features_target,
    split_train_test,
)
from model_risk_validation_lab.validation import evaluate_model, select_preferred_model


def test_models_train_and_return_valid_metrics() -> None:
    """Champion and challenger models should train and produce bounded metrics."""

    data = generate_synthetic_credit_data(DataGenerationConfig(n_samples=3_000, random_state=19))
    features, target = split_features_target(data)
    x_train, x_test, y_train, y_test = split_train_test(features, target, test_size=0.25, random_state=19)

    preprocessor = build_numeric_preprocessor(x_train.columns.tolist())
    champion_model = fit_champion_model(x_train, y_train, preprocessor)
    challenger_model = fit_challenger_model(x_train, y_train, preprocessor)

    champion_metrics = evaluate_model(champion_model, x_test, y_test)
    challenger_metrics = evaluate_model(challenger_model, x_test, y_test)

    for metrics in [champion_metrics, challenger_metrics]:
        assert 0.50 <= metrics.auc <= 1.00
        assert -1.00 <= metrics.gini <= 1.00
        assert 0.00 <= metrics.brier_score <= 1.00
        assert 0.00 <= metrics.ks_statistic <= 1.00
        assert 0.00 <= metrics.default_rate <= 1.00

    selected = select_preferred_model(champion_metrics, challenger_metrics)
    assert selected in {"champion", "challenger"}
