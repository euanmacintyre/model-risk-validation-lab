"""Train the champion PD model on the processed UCI credit dataset.

Workflow:
1. Load processed real dataset from `data/processed/` if available.
2. If missing, run ingestion to fetch and prepare the UCI dataset.
3. Split features/target (`default_flag`), train logistic regression champion model.
4. Evaluate on holdout sample.
5. Save model and metrics artefacts.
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

from model_risk_validation_lab.data_ingestion import (
    DEFAULT_PROCESSED_OUTPUT_PATH,
    ingest_uci_default_credit_data,
)
from model_risk_validation_lab.champion_model import fit_champion_model, predict_pd
from model_risk_validation_lab.preprocessing import (
    TARGET_COLUMN,
    build_preprocessor_from_data,
    split_features_target,
    split_train_test,
)
from model_risk_validation_lab.validation import calculate_ks_statistic

DEFAULT_MODEL_OUTPUT_PATH = Path("outputs/trained_models/champion_logistic_regression.pkl")
DEFAULT_METRICS_OUTPUT_PATH = Path("outputs/metrics/champion_metrics.json")


def load_or_ingest_processed_dataset(processed_data_path: str | Path = DEFAULT_PROCESSED_OUTPUT_PATH) -> pd.DataFrame:
    """Load processed UCI data, or run ingestion if the file does not exist."""

    dataset_path = Path(processed_data_path)
    if dataset_path.exists():
        print(f"[train_model] Loading processed dataset from: {dataset_path}")
        dataframe = pd.read_csv(dataset_path)
    else:
        print(
            "[train_model] Processed dataset not found. "
            "Running ingestion to fetch and prepare UCI data..."
        )
        dataframe = ingest_uci_default_credit_data(processed_output_path=dataset_path)

    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COLUMN}' in processed dataset. "
            f"Available columns: {list(dataframe.columns)}"
        )
    return dataframe


def train_champion_model_on_real_data(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train logistic regression champion model and compute holdout metrics."""

    features, target = split_features_target(data, target_column=target_column)
    x_train, x_test, y_train, y_test = split_train_test(
        features=features,
        target=target,
        test_size=test_size,
        random_state=random_state,
    )

    preprocessor = build_preprocessor_from_data(data, target_column=target_column)
    model = fit_champion_model(x_train, y_train, preprocessor)

    test_predicted_pd = predict_pd(model, x_test)
    test_predicted_flag = (test_predicted_pd >= 0.50).astype(int)

    roc_auc = float(roc_auc_score(y_test, test_predicted_pd))
    ks_statistic = float(calculate_ks_statistic(y_test, test_predicted_pd))
    brier_score = float(brier_score_loss(y_test, test_predicted_pd))
    confusion = confusion_matrix(y_test, test_predicted_flag, labels=[0, 1])

    metrics: dict[str, Any] = {
        "roc_auc": roc_auc,
        "ks_statistic": ks_statistic,
        "brier_score": brier_score,
        "confusion_matrix": confusion.astype(int).tolist(),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "target_column": target_column,
        "classification_threshold": 0.50,
    }
    return model, metrics


def save_model_artifact(model: Pipeline, output_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH) -> Path:
    """Save the trained model pipeline as a pickle artefact."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as file_handle:
        pickle.dump(model, file_handle)
    print(f"[train_model] Saved model artefact: {destination}")
    return destination


def save_metrics(metrics: dict[str, Any], output_path: str | Path = DEFAULT_METRICS_OUTPUT_PATH) -> Path:
    """Save evaluation metrics to JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train_model] Saved metrics: {destination}")
    return destination


def run_training(
    processed_data_path: str | Path = DEFAULT_PROCESSED_OUTPUT_PATH,
    model_output_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH,
    metrics_output_path: str | Path = DEFAULT_METRICS_OUTPUT_PATH,
    test_size: float = 0.30,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full champion training workflow and return metrics."""

    data = load_or_ingest_processed_dataset(processed_data_path=processed_data_path)
    model, metrics = train_champion_model_on_real_data(
        data=data,
        target_column=TARGET_COLUMN,
        test_size=test_size,
        random_state=random_state,
    )

    save_model_artifact(model, output_path=model_output_path)
    save_metrics(metrics, output_path=metrics_output_path)

    print("[train_model] Training complete.")
    print(f"[train_model] Holdout ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"[train_model] Holdout KS: {metrics['ks_statistic']:.4f}")
    print(f"[train_model] Holdout Brier: {metrics['brier_score']:.4f}")
    print(f"[train_model] Confusion matrix: {metrics['confusion_matrix']}")
    return metrics


def main() -> None:
    """Run champion model training from the command line."""

    parser = argparse.ArgumentParser(
        description="Train champion logistic regression on processed UCI credit dataset."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(DEFAULT_PROCESSED_OUTPUT_PATH),
        help=f"Processed dataset path (default: {DEFAULT_PROCESSED_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--model-output",
        type=str,
        default=str(DEFAULT_MODEL_OUTPUT_PATH),
        help=f"Model output path (default: {DEFAULT_MODEL_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--metrics-output",
        type=str,
        default=str(DEFAULT_METRICS_OUTPUT_PATH),
        help=f"Metrics JSON path (default: {DEFAULT_METRICS_OUTPUT_PATH}).",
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

    run_training(
        processed_data_path=args.processed_data,
        model_output_path=args.model_output,
        metrics_output_path=args.metrics_output,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
