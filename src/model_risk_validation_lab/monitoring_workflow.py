"""Model monitoring workflow for shifted samples derived from real UCI data."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib")))

import matplotlib
import numpy as np
import pandas as pd

from model_risk_validation_lab.data_generation import (
    create_leverage_shock_sample,
    create_mild_drift_sample,
    create_recession_like_sample,
)
from model_risk_validation_lab.preprocessing import TARGET_COLUMN, split_features_target
from model_risk_validation_lab.train_model import (
    DEFAULT_MODEL_OUTPUT_PATH,
    load_or_ingest_processed_dataset,
    run_training,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MonitoringScenario = Literal["mild_drift", "recession_like", "leverage_shock"]

DEFAULT_MONITORING_METRICS_PATH = Path("outputs/metrics/monitoring_metrics.json")
DEFAULT_MONITORING_TABLE_PATH = Path("outputs/metrics/monitoring_summary_table.csv")
DEFAULT_PSI_FIGURE_PATH = Path("reports/figures/monitoring_psi.png")
DEFAULT_SCORE_FIGURE_PATH = Path("reports/figures/monitoring_score_distribution.png")


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) with quantile bins.

    PSI formula:
    PSI = sum( (actual_pct - expected_pct) * ln(actual_pct / expected_pct) )
    """

    expected_values = pd.to_numeric(expected, errors="coerce").dropna().to_numpy(dtype=float)
    actual_values = pd.to_numeric(actual, errors="coerce").dropna().to_numpy(dtype=float)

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

    expected_pct = expected_counts / max(expected_counts.sum(), 1)
    actual_pct = actual_counts / max(actual_counts.sum(), 1)

    floor = 1e-6
    expected_pct = np.clip(expected_pct, floor, None)
    actual_pct = np.clip(actual_pct, floor, None)

    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_value)


def get_psi_flag(psi_value: float) -> str:
    """Map PSI values to traffic-light style drift flags."""

    if psi_value <= 0.10:
        return "GREEN"
    if psi_value <= 0.25:
        return "AMBER"
    return "RED"


def select_monitoring_features(data: pd.DataFrame, max_features: int = 6) -> list[str]:
    """Select a concise set of input features for monitoring review."""

    preferred = [
        "pay_0",
        "x6",
        "limit_bal",
        "x1",
        "bill_amt1",
        "x12",
        "bill_amt2",
        "x13",
        "pay_amt1",
        "x18",
        "pay_amt2",
        "x19",
        "age",
        "x5",
    ]
    selected = [column for column in preferred if column in data.columns and column != TARGET_COLUMN]
    if selected:
        return selected[:max_features]

    numeric_columns = [
        column
        for column in data.columns
        if column != TARGET_COLUMN and pd.api.types.is_numeric_dtype(data[column])
    ]
    return numeric_columns[:max_features]


def create_shifted_monitoring_sample(
    base_data: pd.DataFrame,
    scenario: MonitoringScenario,
    n_samples: int,
    random_state: int,
) -> pd.DataFrame:
    """Create one shifted monitoring sample from the real baseline sample."""

    if scenario == "mild_drift":
        return create_mild_drift_sample(base_data, n_samples=n_samples, random_state=random_state)
    if scenario == "recession_like":
        return create_recession_like_sample(base_data, n_samples=n_samples, random_state=random_state)
    if scenario == "leverage_shock":
        return create_leverage_shock_sample(base_data, n_samples=n_samples, random_state=random_state)
    raise ValueError(f"Unsupported scenario: {scenario}")


def load_or_train_champion_model(
    model_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH,
    processed_data_path: str | Path = "data/processed/uci_credit_card_default_modelling.csv",
) -> Any:
    """Load champion model artefact, or train it if missing."""

    destination = Path(model_path)
    if destination.exists():
        print(f"[monitoring] Loading champion model artefact: {destination}")
        with destination.open("rb") as file_handle:
            return pickle.load(file_handle)

    print("[monitoring] Champion model artefact not found. Running training first...")
    run_training(processed_data_path=processed_data_path, model_output_path=destination)
    with destination.open("rb") as file_handle:
        return pickle.load(file_handle)


def build_monitoring_summary_table(
    development_data: pd.DataFrame,
    monitoring_data: pd.DataFrame,
    model: Any,
    selected_features: list[str],
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray]:
    """Create monitoring summary table with feature and score PSI."""

    rows: list[dict[str, Any]] = []
    feature_psi: dict[str, float] = {}

    for feature in selected_features:
        if feature not in monitoring_data.columns:
            continue
        psi_value = calculate_psi(development_data[feature], monitoring_data[feature])
        feature_psi[feature] = psi_value
        rows.append(
            {
                "item": feature,
                "type": "input_feature",
                "psi": psi_value,
                "status": get_psi_flag(psi_value),
                "threshold_note": "GREEN<=0.10, AMBER<=0.25, RED>0.25",
            }
        )

    x_dev, _ = split_features_target(development_data, target_column=TARGET_COLUMN)
    x_mon, _ = split_features_target(monitoring_data, target_column=TARGET_COLUMN)
    dev_scores = model.predict_proba(x_dev)[:, 1]
    mon_scores = model.predict_proba(x_mon)[:, 1]

    score_psi = calculate_psi(pd.Series(dev_scores), pd.Series(mon_scores))
    rows.append(
        {
            "item": "model_score_pd",
            "type": "model_score",
            "psi": score_psi,
            "status": get_psi_flag(score_psi),
            "threshold_note": "GREEN<=0.10, AMBER<=0.25, RED>0.25",
        }
    )

    summary_table = pd.DataFrame(rows).sort_values(["type", "psi"], ascending=[True, False]).reset_index(drop=True)
    overall_flag = "GREEN"
    if "RED" in summary_table["status"].tolist():
        overall_flag = "RED"
    elif "AMBER" in summary_table["status"].tolist():
        overall_flag = "AMBER"

    metrics = {
        "overall_status": overall_flag,
        "feature_psi": {feature: float(value) for feature, value in feature_psi.items()},
        "score_psi": float(score_psi),
        "mean_feature_psi": float(np.mean(list(feature_psi.values()))) if feature_psi else 0.0,
        "development_default_rate": float(pd.to_numeric(development_data[TARGET_COLUMN], errors="coerce").mean()),
        "monitoring_default_rate": float(pd.to_numeric(monitoring_data[TARGET_COLUMN], errors="coerce").mean()),
    }
    metrics["default_rate_shift"] = metrics["monitoring_default_rate"] - metrics["development_default_rate"]
    return summary_table, metrics, dev_scores, mon_scores


def plot_psi_summary(summary_table: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot PSI values for monitored features and model score."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    colors = summary_table["status"].map({"GREEN": "#2E7D32", "AMBER": "#F9A825", "RED": "#C62828"}).tolist()

    plt.figure(figsize=(8, 4.8))
    plt.bar(summary_table["item"], summary_table["psi"], color=colors)
    plt.axhline(0.10, linestyle="--", color="gray", linewidth=1)
    plt.axhline(0.25, linestyle="--", color="gray", linewidth=1)
    plt.ylabel("PSI")
    plt.title("Monitoring PSI Summary")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def plot_score_distributions(
    development_scores: np.ndarray,
    monitoring_scores: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Plot score distribution shift between development and monitoring samples."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.8))
    plt.hist(development_scores, bins=30, alpha=0.55, label="Development", density=True)
    plt.hist(monitoring_scores, bins=30, alpha=0.55, label="Monitoring", density=True)
    plt.xlabel("Predicted PD score")
    plt.ylabel("Density")
    plt.title("Model Score Distribution Shift")
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def run_monitoring(
    processed_data_path: str | Path = "data/processed/uci_credit_card_default_modelling.csv",
    model_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH,
    scenario: MonitoringScenario = "mild_drift",
    n_samples: int = 2_000,
    random_state: int = 42,
    metrics_output_path: str | Path = DEFAULT_MONITORING_METRICS_PATH,
    summary_table_output_path: str | Path = DEFAULT_MONITORING_TABLE_PATH,
    psi_figure_path: str | Path = DEFAULT_PSI_FIGURE_PATH,
    score_figure_path: str | Path = DEFAULT_SCORE_FIGURE_PATH,
) -> dict[str, Any]:
    """Run monitoring on a shifted sample derived from real development data."""

    development_data = load_or_ingest_processed_dataset(processed_data_path=processed_data_path)
    model = load_or_train_champion_model(model_path=model_path, processed_data_path=processed_data_path)

    monitoring_data = create_shifted_monitoring_sample(
        base_data=development_data,
        scenario=scenario,
        n_samples=n_samples,
        random_state=random_state,
    )
    selected_features = select_monitoring_features(development_data)

    summary_table, summary_metrics, development_scores, monitoring_scores = build_monitoring_summary_table(
        development_data=development_data,
        monitoring_data=monitoring_data,
        model=model,
        selected_features=selected_features,
    )

    psi_plot = plot_psi_summary(summary_table, output_path=psi_figure_path)
    score_plot = plot_score_distributions(
        development_scores=development_scores,
        monitoring_scores=monitoring_scores,
        output_path=score_figure_path,
    )

    payload: dict[str, Any] = {
        "scenario": scenario,
        "development_rows": int(len(development_data)),
        "monitoring_rows": int(len(monitoring_data)),
        "selected_features": selected_features,
        "summary_metrics": summary_metrics,
        "summary_table": summary_table.to_dict(orient="records"),
        "figures": {
            "psi_summary": str(psi_plot),
            "score_distribution": str(score_plot),
        },
    }

    metrics_destination = Path(metrics_output_path)
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    table_destination = Path(summary_table_output_path)
    table_destination.parent.mkdir(parents=True, exist_ok=True)
    summary_table.to_csv(table_destination, index=False)

    print(f"[monitoring] Monitoring metrics saved: {metrics_destination}")
    print(f"[monitoring] Monitoring summary table saved: {table_destination}")
    print(f"[monitoring] Overall drift status: {summary_metrics['overall_status']}")
    return payload


def main() -> None:
    """Run monitoring from command line."""

    parser = argparse.ArgumentParser(
        description="Run model monitoring on shifted samples derived from real UCI data."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default="data/processed/uci_credit_card_default_modelling.csv",
        help="Processed development dataset path.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_OUTPUT_PATH),
        help="Champion model artefact path.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="mild_drift",
        choices=["mild_drift", "recession_like", "leverage_shock"],
        help="Shift scenario used to create monitoring sample.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=2_000,
        help="Number of monitoring rows to simulate from real baseline.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for monitoring sample generation.",
    )
    parser.add_argument(
        "--metrics-output",
        type=str,
        default=str(DEFAULT_MONITORING_METRICS_PATH),
        help="JSON output path for monitoring metrics.",
    )
    args = parser.parse_args()

    run_monitoring(
        processed_data_path=args.processed_data,
        model_path=args.model_path,
        scenario=args.scenario,
        n_samples=args.n_samples,
        random_state=args.random_state,
        metrics_output_path=args.metrics_output,
    )


if __name__ == "__main__":
    main()
