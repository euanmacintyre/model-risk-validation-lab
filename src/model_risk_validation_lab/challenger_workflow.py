"""Train a challenger model and compare it against the champion.

This script uses the same real UCI processed dataset and one shared holdout
split so champion and challenger metrics are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

from model_risk_validation_lab.data_ingestion import DEFAULT_PROCESSED_OUTPUT_PATH
from model_risk_validation_lab.challenger_model import (
    fit_challenger_model as fit_challenger_pipeline,
    predict_pd as predict_challenger_pd,
)
from model_risk_validation_lab.champion_model import (
    fit_champion_model as fit_champion_pipeline,
    predict_pd as predict_champion_pd,
)
from model_risk_validation_lab.preprocessing import (
    TARGET_COLUMN,
    build_preprocessor_from_data,
    split_features_target,
    split_train_test,
)
from model_risk_validation_lab.validation import calculate_ks_statistic
from model_risk_validation_lab.train_model import load_or_ingest_processed_dataset

DEFAULT_CHALLENGER_MODEL_OUTPUT_PATH = Path("outputs/trained_models/challenger_random_forest.pkl")
DEFAULT_COMPARISON_METRICS_OUTPUT_PATH = Path("outputs/metrics/champion_vs_challenger_metrics.json")


def _evaluate_holdout_metrics(
    target: pd.Series,
    predicted_pd: pd.Series | pd.Index | list[float] | Any,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute holdout metrics used for champion/challenger comparison."""

    predicted_pd_series = pd.Series(predicted_pd, dtype=float)
    predicted_flag = (predicted_pd_series >= threshold).astype(int)
    confusion = confusion_matrix(target, predicted_flag, labels=[0, 1])

    return {
        "roc_auc": float(roc_auc_score(target, predicted_pd_series)),
        "ks_statistic": float(calculate_ks_statistic(target, predicted_pd_series.to_numpy())),
        "brier_score": float(brier_score_loss(target, predicted_pd_series)),
        "confusion_matrix": confusion.astype(int).tolist(),
        "classification_threshold": threshold,
    }


def compare_models_on_same_holdout(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train champion/challenger on one split and return comparison metrics."""

    features, target = split_features_target(data, target_column=target_column)
    x_train, x_test, y_train, y_test = split_train_test(
        features=features,
        target=target,
        test_size=test_size,
        random_state=random_state,
    )

    champion_preprocessor = build_preprocessor_from_data(data, target_column=target_column)
    challenger_preprocessor = build_preprocessor_from_data(data, target_column=target_column)

    # Champion is easier to explain to risk committees and auditors.
    champion_model = fit_champion_pipeline(x_train, y_train, champion_preprocessor)
    # Challenger may improve rank-order power but adds governance complexity.
    challenger_model = fit_challenger_pipeline(x_train, y_train, challenger_preprocessor)

    champion_pd = predict_champion_pd(champion_model, x_test)
    challenger_pd = predict_challenger_pd(challenger_model, x_test)

    champion_metrics = _evaluate_holdout_metrics(y_test, champion_pd)
    challenger_metrics = _evaluate_holdout_metrics(y_test, challenger_pd)

    auc_delta = challenger_metrics["roc_auc"] - champion_metrics["roc_auc"]
    brier_delta = challenger_metrics["brier_score"] - champion_metrics["brier_score"]

    # Conservative governance rule: only prefer challenger for clear lift without calibration harm.
    preferred_model = "champion"
    if auc_delta > 0.005 and brier_delta <= 0.005:
        preferred_model = "challenger"

    comparison_metrics: dict[str, Any] = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "target_column": target_column,
        "champion": champion_metrics,
        "challenger": challenger_metrics,
        "delta_roc_auc_challenger_minus_champion": float(auc_delta),
        "delta_ks_challenger_minus_champion": float(
            challenger_metrics["ks_statistic"] - champion_metrics["ks_statistic"]
        ),
        "delta_brier_challenger_minus_champion": float(brier_delta),
        "preferred_model_under_conservative_rule": preferred_model,
    }
    return challenger_model, comparison_metrics


def save_challenger_model_artifact(
    model: Pipeline,
    output_path: str | Path = DEFAULT_CHALLENGER_MODEL_OUTPUT_PATH,
) -> Path:
    """Save the challenger model artefact."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as file_handle:
        pickle.dump(model, file_handle)
    print(f"[challenger_model] Saved challenger model artefact: {destination}")
    return destination


def save_comparison_metrics(
    metrics: dict[str, Any],
    output_path: str | Path = DEFAULT_COMPARISON_METRICS_OUTPUT_PATH,
) -> Path:
    """Save champion/challenger comparison metrics as JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[challenger_model] Saved comparison metrics: {destination}")
    return destination


def run_challenger_workflow(
    processed_data_path: str | Path = DEFAULT_PROCESSED_OUTPUT_PATH,
    challenger_model_output_path: str | Path = DEFAULT_CHALLENGER_MODEL_OUTPUT_PATH,
    comparison_metrics_output_path: str | Path = DEFAULT_COMPARISON_METRICS_OUTPUT_PATH,
    test_size: float = 0.30,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full challenger workflow and return comparison metrics."""

    data = load_or_ingest_processed_dataset(processed_data_path=processed_data_path)
    challenger_model, comparison_metrics = compare_models_on_same_holdout(
        data=data,
        target_column=TARGET_COLUMN,
        test_size=test_size,
        random_state=random_state,
    )

    save_challenger_model_artifact(challenger_model, output_path=challenger_model_output_path)
    save_comparison_metrics(comparison_metrics, output_path=comparison_metrics_output_path)

    print("[challenger_model] Champion vs challenger comparison complete.")
    print(
        "[challenger_model] Champion ROC AUC / Challenger ROC AUC: "
        f"{comparison_metrics['champion']['roc_auc']:.4f} / {comparison_metrics['challenger']['roc_auc']:.4f}"
    )
    print(
        "[challenger_model] Preferred model (conservative rule): "
        f"{comparison_metrics['preferred_model_under_conservative_rule']}"
    )
    return comparison_metrics


def main() -> None:
    """Run challenger training and comparison from the command line."""

    parser = argparse.ArgumentParser(
        description="Train challenger model and compare against champion on the same holdout sample."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(DEFAULT_PROCESSED_OUTPUT_PATH),
        help=f"Processed dataset path (default: {DEFAULT_PROCESSED_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--challenger-model-output",
        type=str,
        default=str(DEFAULT_CHALLENGER_MODEL_OUTPUT_PATH),
        help=f"Challenger model output path (default: {DEFAULT_CHALLENGER_MODEL_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--comparison-metrics-output",
        type=str,
        default=str(DEFAULT_COMPARISON_METRICS_OUTPUT_PATH),
        help=f"Comparison metrics output path (default: {DEFAULT_COMPARISON_METRICS_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.30,
        help="Holdout proportion for validation split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for train/test split.",
    )
    args = parser.parse_args()

    run_challenger_workflow(
        processed_data_path=args.processed_data,
        challenger_model_output_path=args.challenger_model_output,
        comparison_metrics_output_path=args.comparison_metrics_output,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
