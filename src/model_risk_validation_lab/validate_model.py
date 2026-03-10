"""Independent-style validation workflow for UCI retail credit PD models.

This script is intentionally framed as model validation rather than model
development:
- verify data integrity and basic model implementation controls
- assess discriminatory power and calibration on holdout data
- challenge score behavior through simple sensitivity checks
- provide a traffic-light summary for governance conversations
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from datetime import date
from numbers import Real
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib")))

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from model_risk_validation_lab.challenger_model_workflow import run_challenger_workflow
from model_risk_validation_lab.train_model import (
    DEFAULT_MODEL_OUTPUT_PATH,
    DEFAULT_METRICS_OUTPUT_PATH,
    load_or_ingest_processed_dataset,
    run_training,
)
from model_risk_validation_lab.preprocessing import TARGET_COLUMN, split_features_target, split_train_test

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_CHALLENGER_MODEL_PATH = Path("outputs/trained_models/challenger_random_forest.pkl")
DEFAULT_COMPARISON_METRICS_PATH = Path("outputs/metrics/champion_vs_challenger_metrics.json")
DEFAULT_VALIDATION_SUMMARY_PATH = Path("outputs/metrics/independent_validation_summary.json")
DEFAULT_CALIBRATION_TABLE_PATH = Path("outputs/metrics/independent_calibration_table.csv")
DEFAULT_SENSITIVITY_PATH = Path("outputs/metrics/independent_sensitivity_analysis.csv")
DEFAULT_REPORT_PATH = Path("reports/validation_report.md")
DEFAULT_FIGURES_DIR = Path("reports/figures")


def compute_roc_auc(target: pd.Series, predicted_pd: np.ndarray) -> float:
    """Compute ROC AUC for binary default target."""

    return float(roc_auc_score(target, predicted_pd))


def compute_ks_statistic(target: pd.Series, predicted_pd: np.ndarray) -> float:
    """Compute KS statistic using empirical cumulative distributions."""

    target_array = np.asarray(target, dtype=int)
    score_array = np.asarray(predicted_pd, dtype=float)

    defaults = int(target_array.sum())
    non_defaults = int(target_array.shape[0] - defaults)
    if defaults == 0 or non_defaults == 0:
        return 0.0

    order = np.argsort(score_array)
    sorted_target = target_array[order]

    cumulative_bad = np.cumsum(sorted_target) / defaults
    cumulative_good = np.cumsum(1 - sorted_target) / non_defaults
    return float(np.max(np.abs(cumulative_bad - cumulative_good)))


def compute_brier_score(target: pd.Series, predicted_pd: np.ndarray) -> float:
    """Compute Brier score for probability calibration quality."""

    return float(brier_score_loss(target, predicted_pd))


def build_calibration_table(
    target: pd.Series,
    predicted_pd: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Build decile-style calibration table."""

    frame = pd.DataFrame(
        {
            "default_flag": np.asarray(target, dtype=int),
            "predicted_pd": np.asarray(predicted_pd, dtype=float),
        }
    )
    frame["score_bin"] = pd.qcut(frame["predicted_pd"], q=n_bins, duplicates="drop")

    calibration = (
        frame.groupby("score_bin", observed=False)
        .agg(
            bucket_count=("default_flag", "size"),
            observed_default_rate=("default_flag", "mean"),
            mean_predicted_pd=("predicted_pd", "mean"),
        )
        .reset_index()
    )
    calibration["calibration_gap"] = (
        calibration["observed_default_rate"] - calibration["mean_predicted_pd"]
    )
    calibration["abs_calibration_gap"] = calibration["calibration_gap"].abs()
    calibration["score_bin"] = calibration["score_bin"].astype(str)
    return calibration


def review_score_distribution(target: pd.Series, predicted_pd: np.ndarray) -> dict[str, float]:
    """Review score distribution and class separation."""

    target_array = np.asarray(target, dtype=int)
    score_series = pd.Series(np.asarray(predicted_pd, dtype=float))
    bad_scores = score_series[target_array == 1]
    good_scores = score_series[target_array == 0]

    bad_mean = float(bad_scores.mean()) if not bad_scores.empty else 0.0
    good_mean = float(good_scores.mean()) if not good_scores.empty else 0.0
    separation_gap = bad_mean - good_mean

    return {
        "mean_score": float(score_series.mean()),
        "std_score": float(score_series.std(ddof=0)),
        "p10_score": float(score_series.quantile(0.10)),
        "p50_score": float(score_series.quantile(0.50)),
        "p90_score": float(score_series.quantile(0.90)),
        "mean_score_defaulted": bad_mean,
        "mean_score_non_defaulted": good_mean,
        "separation_gap": float(separation_gap),
    }


def run_data_integrity_checks(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Run basic data integrity checks expected in independent validation."""

    checks: list[dict[str, Any]] = []

    target_present = target_column in data.columns
    checks.append(
        {
            "check": "Target column present",
            "value": bool(target_present),
            "status": "GREEN" if target_present else "RED",
            "details": f"Column '{target_column}' must exist.",
        }
    )

    row_count = int(len(data))
    row_status = "GREEN" if row_count >= 1_000 else ("AMBER" if row_count >= 300 else "RED")
    checks.append(
        {
            "check": "Row count sufficiency",
            "value": row_count,
            "status": row_status,
            "details": "Validation sample size should be large enough for stable statistics.",
        }
    )

    duplicate_ratio = float(data.duplicated().mean()) if row_count > 0 else 1.0
    duplicate_status = "GREEN" if duplicate_ratio <= 0.01 else ("AMBER" if duplicate_ratio <= 0.03 else "RED")
    checks.append(
        {
            "check": "Duplicate row ratio",
            "value": duplicate_ratio,
            "status": duplicate_status,
            "details": "High duplication can bias discrimination and calibration estimates.",
        }
    )

    missing_ratio = float(data.isna().mean().mean()) if row_count > 0 else 1.0
    missing_status = "GREEN" if missing_ratio <= 0.01 else ("AMBER" if missing_ratio <= 0.05 else "RED")
    checks.append(
        {
            "check": "Overall missingness ratio",
            "value": missing_ratio,
            "status": missing_status,
            "details": "Material missingness may invalidate comparison with development assumptions.",
        }
    )

    if target_present:
        unique_targets = set(pd.Series(data[target_column]).dropna().astype(int).unique().tolist())
        is_binary_target = unique_targets.issubset({0, 1}) and len(unique_targets) > 0
    else:
        unique_targets = set()
        is_binary_target = False
    checks.append(
        {
            "check": "Target binary validation",
            "value": sorted(unique_targets),
            "status": "GREEN" if is_binary_target else "RED",
            "details": "Expected target values are {0, 1}.",
        }
    )

    numeric_data = data.select_dtypes(include=[np.number])
    has_infinite = bool(np.isinf(numeric_data.to_numpy(dtype=float)).any()) if not numeric_data.empty else False
    checks.append(
        {
            "check": "Infinite numeric values",
            "value": has_infinite,
            "status": "RED" if has_infinite else "GREEN",
            "details": "Infinite values indicate an invalid preprocessing state.",
        }
    )

    return checks


def run_simple_sensitivity_analysis(
    model: Any,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Apply simple stress shocks and assess directional score response."""

    baseline_pd = float(model.predict_proba(features)[:, 1].mean())
    scenarios: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = []

    if "pay_0" in features.columns:
        scenarios.append(
            (
                "Higher delinquency status (pay_0 + 1)",
                lambda frame: frame.assign(pay_0=frame["pay_0"] + 1),
            )
        )
    if "bill_amt1" in features.columns:
        scenarios.append(
            (
                "Higher billed amount (bill_amt1 + 20%)",
                lambda frame: frame.assign(bill_amt1=frame["bill_amt1"] * 1.20),
            )
        )
    if "pay_amt1" in features.columns:
        scenarios.append(
            (
                "Lower repayment amount (pay_amt1 - 20%)",
                lambda frame: frame.assign(pay_amt1=frame["pay_amt1"] * 0.80),
            )
        )

    if not scenarios:
        numeric_cols = list(features.select_dtypes(include=[np.number]).columns[:1])
        if numeric_cols:
            feature_name = numeric_cols[0]
            scenarios.append(
                (
                    f"Higher risk proxy ({feature_name} + 10%)",
                    lambda frame, col=feature_name: frame.assign(**{col: frame[col] * 1.10}),
                )
            )

    rows: list[dict[str, Any]] = [
        {
            "scenario": "Baseline",
            "mean_predicted_pd": baseline_pd,
            "pd_change_vs_baseline": 0.0,
            "status": "GREEN",
        }
    ]
    for scenario_name, scenario_fn in scenarios:
        stressed = scenario_fn(features.copy())
        stressed_pd = float(model.predict_proba(stressed)[:, 1].mean())
        delta = stressed_pd - baseline_pd
        status = "GREEN" if delta > 0.0005 else ("AMBER" if abs(delta) <= 0.0005 else "RED")
        rows.append(
            {
                "scenario": scenario_name,
                "mean_predicted_pd": stressed_pd,
                "pd_change_vs_baseline": delta,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def plot_roc_comparison(
    target: pd.Series,
    champion_pd: np.ndarray,
    challenger_pd: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save ROC curve comparison figure."""

    fpr_champion, tpr_champion, _ = roc_curve(target, champion_pd)
    fpr_challenger, tpr_challenger, _ = roc_curve(target, challenger_pd)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr_champion, tpr_champion, label="Champion (Logistic)")
    plt.plot(fpr_challenger, tpr_challenger, label="Challenger (Random Forest)")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="No skill")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison (Independent Validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def plot_calibration_comparison(
    champion_calibration: pd.DataFrame,
    challenger_calibration: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save calibration comparison figure."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    plt.plot(
        champion_calibration["mean_predicted_pd"],
        champion_calibration["observed_default_rate"],
        marker="o",
        label="Champion",
    )
    plt.plot(
        challenger_calibration["mean_predicted_pd"],
        challenger_calibration["observed_default_rate"],
        marker="s",
        label="Challenger",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    plt.xlabel("Mean Predicted PD")
    plt.ylabel("Observed Default Rate")
    plt.title("Calibration Review (Independent Validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def plot_score_distribution(
    target: pd.Series,
    champion_pd: np.ndarray,
    challenger_pd: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save score distribution review figure."""

    target_array = np.asarray(target, dtype=int)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    axes[0].hist(np.asarray(champion_pd)[target_array == 0], bins=25, alpha=0.6, label="Non-default")
    axes[0].hist(np.asarray(champion_pd)[target_array == 1], bins=25, alpha=0.6, label="Default")
    axes[0].set_title("Champion Score Distribution")
    axes[0].set_xlabel("Predicted PD")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].hist(np.asarray(challenger_pd)[target_array == 0], bins=25, alpha=0.6, label="Non-default")
    axes[1].hist(np.asarray(challenger_pd)[target_array == 1], bins=25, alpha=0.6, label="Default")
    axes[1].set_title("Challenger Score Distribution")
    axes[1].set_xlabel("Predicted PD")
    axes[1].legend()

    fig.suptitle("Score Distribution Review (Independent Validation)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


def _status_from_conditions(is_green: bool, is_amber: bool) -> str:
    """Map threshold conditions to traffic-light statuses."""

    if is_green:
        return "GREEN"
    if is_amber:
        return "AMBER"
    return "RED"


def _aggregate_status(statuses: list[str]) -> str:
    """Aggregate multiple traffic-light outcomes."""

    if "RED" in statuses:
        return "RED"
    if "AMBER" in statuses:
        return "AMBER"
    return "GREEN"


def _build_metric_assessment(roc_auc: float, ks_stat: float, brier: float) -> dict[str, Any]:
    """Build metric values with independent-style status assessments."""

    roc_status = _status_from_conditions(roc_auc >= 0.70, roc_auc >= 0.65)
    ks_status = _status_from_conditions(ks_stat >= 0.30, ks_stat >= 0.20)
    brier_status = _status_from_conditions(brier <= 0.17, brier <= 0.22)
    aggregate = _aggregate_status([roc_status, ks_status, brier_status])

    return {
        "roc_auc": {"value": roc_auc, "status": roc_status},
        "ks_statistic": {"value": ks_stat, "status": ks_status},
        "brier_score": {"value": brier, "status": brier_status},
        "overall_status": aggregate,
    }


def _load_model(model_path: str | Path) -> Any:
    """Load a pickled model pipeline."""

    with Path(model_path).open("rb") as file_handle:
        return pickle.load(file_handle)


def run_independent_validation(
    processed_data_path: str | Path,
    champion_model_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH,
    challenger_model_path: str | Path = DEFAULT_CHALLENGER_MODEL_PATH,
    test_size: float = 0.30,
    random_state: int = 42,
    summary_output_path: str | Path = DEFAULT_VALIDATION_SUMMARY_PATH,
    calibration_output_path: str | Path = DEFAULT_CALIBRATION_TABLE_PATH,
    sensitivity_output_path: str | Path = DEFAULT_SENSITIVITY_PATH,
    report_output_path: str | Path = DEFAULT_REPORT_PATH,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full independent-style validation workflow."""

    data = load_or_ingest_processed_dataset(processed_data_path=processed_data_path)
    integrity_checks = run_data_integrity_checks(data, target_column=TARGET_COLUMN)

    champion_model_file = Path(champion_model_path)
    challenger_model_file = Path(challenger_model_path)
    if not champion_model_file.exists():
        print("[validate_model] Champion artefact missing. Running champion training first...")
        run_training(
            processed_data_path=processed_data_path,
            model_output_path=champion_model_file,
            metrics_output_path=DEFAULT_METRICS_OUTPUT_PATH,
            test_size=test_size,
            random_state=random_state,
        )
    if not challenger_model_file.exists():
        print("[validate_model] Challenger artefact missing. Running challenger workflow first...")
        run_challenger_workflow(
            processed_data_path=processed_data_path,
            challenger_model_output_path=challenger_model_file,
            comparison_metrics_output_path=DEFAULT_COMPARISON_METRICS_PATH,
            test_size=test_size,
            random_state=random_state,
        )

    features, target = split_features_target(data, target_column=TARGET_COLUMN)
    _, x_test, _, y_test = split_train_test(
        features=features,
        target=target,
        test_size=test_size,
        random_state=random_state,
    )

    champion_model = _load_model(champion_model_file)
    challenger_model = _load_model(challenger_model_file)

    champion_pd = champion_model.predict_proba(x_test)[:, 1]
    challenger_pd = challenger_model.predict_proba(x_test)[:, 1]

    champion_roc_auc = compute_roc_auc(y_test, champion_pd)
    champion_ks = compute_ks_statistic(y_test, champion_pd)
    champion_brier = compute_brier_score(y_test, champion_pd)

    challenger_roc_auc = compute_roc_auc(y_test, challenger_pd)
    challenger_ks = compute_ks_statistic(y_test, challenger_pd)
    challenger_brier = compute_brier_score(y_test, challenger_pd)

    champion_calibration = build_calibration_table(y_test, champion_pd, n_bins=10)
    challenger_calibration = build_calibration_table(y_test, challenger_pd, n_bins=10)
    champion_distribution = review_score_distribution(y_test, champion_pd)
    challenger_distribution = review_score_distribution(y_test, challenger_pd)

    champion_sensitivity = run_simple_sensitivity_analysis(champion_model, x_test)
    challenger_sensitivity = run_simple_sensitivity_analysis(challenger_model, x_test)
    champion_sensitivity["model"] = "champion"
    challenger_sensitivity["model"] = "challenger"
    sensitivity_table = pd.concat([champion_sensitivity, challenger_sensitivity], ignore_index=True)

    calibration_combined = champion_calibration.copy()
    calibration_combined["model"] = "champion"
    challenger_calibration_labeled = challenger_calibration.copy()
    challenger_calibration_labeled["model"] = "challenger"
    calibration_combined = pd.concat([calibration_combined, challenger_calibration_labeled], ignore_index=True)

    figures = Path(figures_dir)
    roc_path = plot_roc_comparison(y_test, champion_pd, challenger_pd, figures / "validation_roc_curve.png")
    calibration_path = plot_calibration_comparison(
        champion_calibration,
        challenger_calibration,
        figures / "validation_calibration_curve.png",
    )
    distribution_path = plot_score_distribution(
        y_test,
        champion_pd,
        challenger_pd,
        figures / "validation_score_distribution.png",
    )

    champion_metric_assessment = _build_metric_assessment(champion_roc_auc, champion_ks, champion_brier)
    challenger_metric_assessment = _build_metric_assessment(challenger_roc_auc, challenger_ks, challenger_brier)

    champion_calibration_mae = float(champion_calibration["abs_calibration_gap"].mean())
    challenger_calibration_mae = float(challenger_calibration["abs_calibration_gap"].mean())
    champion_calibration_status = _status_from_conditions(
        champion_calibration_mae <= 0.03, champion_calibration_mae <= 0.06
    )
    challenger_calibration_status = _status_from_conditions(
        challenger_calibration_mae <= 0.03, challenger_calibration_mae <= 0.06
    )

    champion_distribution_status = _status_from_conditions(
        champion_distribution["separation_gap"] >= 0.05,
        champion_distribution["separation_gap"] >= 0.02,
    )
    challenger_distribution_status = _status_from_conditions(
        challenger_distribution["separation_gap"] >= 0.05,
        challenger_distribution["separation_gap"] >= 0.02,
    )

    sensitivity_status = _aggregate_status(sensitivity_table["status"].tolist())
    integrity_status = _aggregate_status([check["status"] for check in integrity_checks])

    summary_statuses = [
        integrity_status,
        champion_metric_assessment["overall_status"],
        challenger_metric_assessment["overall_status"],
        champion_calibration_status,
        challenger_calibration_status,
        champion_distribution_status,
        challenger_distribution_status,
        sensitivity_status,
    ]
    overall_status = _aggregate_status(summary_statuses)

    validation_summary: dict[str, Any] = {
        "validation_date": date.today().isoformat(),
        "scope": "Independent review of champion and challenger PD models on UCI holdout sample",
        "overall_status": overall_status,
        "dataset": {
            "rows_total": int(len(data)),
            "rows_holdout": int(len(x_test)),
            "target_column": TARGET_COLUMN,
            "processed_data_path": str(processed_data_path),
        },
        "data_integrity": {
            "status": integrity_status,
            "checks": integrity_checks,
        },
        "champion_assessment": {
            "metrics": champion_metric_assessment,
            "calibration_mae": champion_calibration_mae,
            "calibration_status": champion_calibration_status,
            "score_distribution": champion_distribution,
            "score_distribution_status": champion_distribution_status,
        },
        "challenger_assessment": {
            "metrics": challenger_metric_assessment,
            "calibration_mae": challenger_calibration_mae,
            "calibration_status": challenger_calibration_status,
            "score_distribution": challenger_distribution,
            "score_distribution_status": challenger_distribution_status,
        },
        "sensitivity_analysis": {
            "status": sensitivity_status,
            "scenario_count": int(len(sensitivity_table) - 2),
        },
        "figures": {
            "roc_curve": str(roc_path),
            "calibration_curve": str(calibration_path),
            "score_distribution": str(distribution_path),
        },
    }

    summary_path = Path(summary_output_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(validation_summary, indent=2), encoding="utf-8")

    calibration_path_csv = Path(calibration_output_path)
    calibration_path_csv.parent.mkdir(parents=True, exist_ok=True)
    calibration_combined.to_csv(calibration_path_csv, index=False)

    sensitivity_path_csv = Path(sensitivity_output_path)
    sensitivity_path_csv.parent.mkdir(parents=True, exist_ok=True)
    sensitivity_table.to_csv(sensitivity_path_csv, index=False)

    report_path = Path(report_output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = _build_validation_markdown_report(validation_summary, sensitivity_table)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"[validate_model] Validation summary saved: {summary_path}")
    print(f"[validate_model] Calibration table saved: {calibration_path_csv}")
    print(f"[validate_model] Sensitivity analysis saved: {sensitivity_path_csv}")
    print(f"[validate_model] Validation report saved: {report_path}")
    print(f"[validate_model] Overall traffic-light status: {overall_status}")
    return validation_summary


def _build_validation_markdown_report(
    summary: dict[str, Any],
    sensitivity_table: pd.DataFrame,
) -> str:
    """Build validator-style markdown summary."""

    lines = [
        "# Independent Model Validation Report",
        "",
        f"- Validation date: {summary['validation_date']}",
        f"- Scope: {summary['scope']}",
        f"- Overall status: **{summary['overall_status']}**",
        "",
        "## Data Integrity",
        f"- Status: **{summary['data_integrity']['status']}**",
    ]
    for check in summary["data_integrity"]["checks"]:
        lines.append(f"- {check['check']}: {check['status']} (value={check['value']})")

    lines.extend(
        [
            "",
            "## Champion Assessment",
            f"- Metric status: **{summary['champion_assessment']['metrics']['overall_status']}**",
            f"- Calibration status: **{summary['champion_assessment']['calibration_status']}**",
            f"- Score distribution status: **{summary['champion_assessment']['score_distribution_status']}**",
            "",
            "## Challenger Assessment",
            f"- Metric status: **{summary['challenger_assessment']['metrics']['overall_status']}**",
            f"- Calibration status: **{summary['challenger_assessment']['calibration_status']}**",
            f"- Score distribution status: **{summary['challenger_assessment']['score_distribution_status']}**",
            "",
            "## Sensitivity Analysis",
            f"- Status: **{summary['sensitivity_analysis']['status']}**",
            "",
            _dataframe_to_markdown(sensitivity_table),
            "",
            "## Figures",
            f"- ROC curve: `{summary['figures']['roc_curve']}`",
            f"- Calibration curve: `{summary['figures']['calibration_curve']}`",
            f"- Score distribution: `{summary['figures']['score_distribution']}`",
            "",
        ]
    )

    return "\n".join(lines)


def _dataframe_to_markdown(table: pd.DataFrame) -> str:
    """Render a markdown table without optional tabulate dependency."""

    columns = [str(column) for column in table.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows: list[str] = []
    for row in table.itertuples(index=False, name=None):
        formatted_row: list[str] = []
        for value in row:
            if isinstance(value, Real) and not isinstance(value, bool):
                formatted_row.append(f"{float(value):.4f}")
            else:
                formatted_row.append(str(value))
        rows.append("| " + " | ".join(formatted_row) + " |")
    return "\n".join([header, separator, *rows]) if rows else "\n".join([header, separator])


def main() -> None:
    """Run independent validation from the command line."""

    parser = argparse.ArgumentParser(
        description="Run independent-style validation for UCI PD champion/challenger models."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default="data/processed/uci_credit_card_default_modelling.csv",
        help="Processed dataset path.",
    )
    parser.add_argument(
        "--champion-model",
        type=str,
        default=str(DEFAULT_MODEL_OUTPUT_PATH),
        help="Champion model artefact path.",
    )
    parser.add_argument(
        "--challenger-model",
        type=str,
        default=str(DEFAULT_CHALLENGER_MODEL_PATH),
        help="Challenger model artefact path.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.30,
        help="Holdout proportion used for independent testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for holdout split.",
    )
    parser.add_argument(
        "--summary-output",
        type=str,
        default=str(DEFAULT_VALIDATION_SUMMARY_PATH),
        help="Validation summary JSON output path.",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default=str(DEFAULT_FIGURES_DIR),
        help="Directory for validation figures.",
    )
    args = parser.parse_args()

    run_independent_validation(
        processed_data_path=args.processed_data,
        champion_model_path=args.champion_model,
        challenger_model_path=args.challenger_model,
        test_size=args.test_size,
        random_state=args.random_state,
        summary_output_path=args.summary_output,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    main()
