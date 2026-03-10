"""Stress testing workflow for the UCI-based model risk project."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib")))

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import brier_score_loss, roc_auc_score

from model_risk_validation_lab.data_generation import (
    BILL_AMOUNT_CANDIDATES,
    LIMIT_BAL_CANDIDATES,
    PAYMENT_AMOUNT_CANDIDATES,
    PAY_STATUS_CANDIDATES,
    load_real_development_dataset,
)
from model_risk_validation_lab.preprocessing import TARGET_COLUMN, split_features_target
from model_risk_validation_lab.train_model import DEFAULT_MODEL_OUTPUT_PATH, run_training
from model_risk_validation_lab.validation import calculate_ks_statistic

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/stress_scenarios.yaml")
DEFAULT_METRICS_OUTPUT_PATH = Path("outputs/metrics/stress_testing_metrics.json")
DEFAULT_TABLE_OUTPUT_PATH = Path("outputs/metrics/stress_testing_summary_table.csv")
DEFAULT_PD_RATE_FIGURE_PATH = Path("reports/figures/stress_predicted_default_rates.png")
DEFAULT_SCORE_DISTRIBUTION_FIGURE_PATH = Path("reports/figures/stress_score_distributions.png")


@dataclass(frozen=True)
class StressScenarioConfig:
    """Simple stress scenario configuration."""

    name: str
    label: str
    description: str
    bill_amount_multiplier: float
    payment_amount_multiplier: float
    limit_balance_multiplier: float
    pay_status_shift_probability: float
    pay_status_shift_size: int
    default_uplift_probability: float
    variable_shifts: list[str] = field(default_factory=list)


def load_stress_scenarios(config_path: str | Path = DEFAULT_CONFIG_PATH) -> list[StressScenarioConfig]:
    """Load stress scenarios from YAML."""

    config_file = Path(config_path)
    config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    scenarios_raw = config.get("scenarios", [])
    if not scenarios_raw:
        raise ValueError(f"No scenarios found in config: {config_file}")

    scenarios: list[StressScenarioConfig] = []
    for item in scenarios_raw:
        scenarios.append(
            StressScenarioConfig(
                name=str(item["name"]),
                label=str(item.get("label", item["name"])),
                description=str(item.get("description", "")),
                bill_amount_multiplier=float(item.get("bill_amount_multiplier", 1.0)),
                payment_amount_multiplier=float(item.get("payment_amount_multiplier", 1.0)),
                limit_balance_multiplier=float(item.get("limit_balance_multiplier", 1.0)),
                pay_status_shift_probability=float(item.get("pay_status_shift_probability", 0.0)),
                pay_status_shift_size=int(item.get("pay_status_shift_size", 0)),
                default_uplift_probability=float(item.get("default_uplift_probability", 0.0)),
                variable_shifts=[str(line) for line in item.get("variable_shifts", [])],
            )
        )
    return scenarios


def _resolve_columns(data: pd.DataFrame, candidate_groups: list[list[str]] | list[str]) -> list[str]:
    """Resolve first-available column names from candidate groups."""

    if candidate_groups and isinstance(candidate_groups[0], str):
        return [column for column in candidate_groups if column in data.columns]  # type: ignore[arg-type]

    resolved: list[str] = []
    for group in candidate_groups:  # type: ignore[assignment]
        selected = next((name for name in group if name in data.columns), None)
        if selected is not None:
            resolved.append(selected)
    return resolved


def _sample_baseline_population(
    development_data: pd.DataFrame,
    n_samples: int,
    random_state: int,
) -> pd.DataFrame:
    """Sample one baseline population used for all stressed scenarios."""

    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    replace = n_samples > len(development_data)
    return development_data.sample(
        n=n_samples,
        replace=replace,
        random_state=random_state,
    ).reset_index(drop=True)


def _scale_columns(data: pd.DataFrame, columns: list[str], multiplier: float, lower_bound: float = 0.0) -> None:
    """Scale numeric columns in place."""

    for column in columns:
        data[column] = (pd.to_numeric(data[column], errors="coerce") * multiplier).clip(lower=lower_bound)


def _apply_pay_status_shift(
    data: pd.DataFrame,
    columns: list[str],
    probability: float,
    shift_size: int,
    rng: np.random.Generator,
) -> None:
    """Shift delinquency status for a subset of rows."""

    if shift_size == 0 or probability <= 0:
        return
    for column in columns:
        values = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)
        shift_flags = rng.binomial(1, probability, size=len(data))
        data[column] = (values + shift_size * shift_flags).clip(lower=-2, upper=9).astype(int)


def _apply_default_uplift(data: pd.DataFrame, probability: float, rng: np.random.Generator) -> None:
    """Increase defaults by flipping part of non-default population."""

    if probability <= 0 or TARGET_COLUMN not in data.columns:
        return
    target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce").fillna(0).astype(int).to_numpy(copy=True)
    non_default_mask = target == 0
    non_default_count = int(non_default_mask.sum())
    if non_default_count == 0:
        data[TARGET_COLUMN] = target
        return
    flip_flags = rng.binomial(1, probability, size=non_default_count).astype(bool)
    target[non_default_mask] = np.where(flip_flags, 1, 0)
    data[TARGET_COLUMN] = target.astype(int)


def apply_stress_scenario(
    baseline_sample: pd.DataFrame,
    scenario: StressScenarioConfig,
    random_state: int,
) -> pd.DataFrame:
    """Apply a scenario's simple stress shifts to baseline sample."""

    stressed = baseline_sample.copy()
    rng = np.random.default_rng(random_state)

    bill_columns = _resolve_columns(stressed, BILL_AMOUNT_CANDIDATES)
    payment_columns = _resolve_columns(stressed, PAYMENT_AMOUNT_CANDIDATES)
    limit_columns = _resolve_columns(stressed, LIMIT_BAL_CANDIDATES)
    pay_status_columns = _resolve_columns(stressed, PAY_STATUS_CANDIDATES)

    _scale_columns(stressed, bill_columns, multiplier=scenario.bill_amount_multiplier)
    _scale_columns(stressed, payment_columns, multiplier=scenario.payment_amount_multiplier)
    _scale_columns(stressed, limit_columns, multiplier=scenario.limit_balance_multiplier, lower_bound=1_000.0)
    _apply_pay_status_shift(
        stressed,
        columns=pay_status_columns,
        probability=scenario.pay_status_shift_probability,
        shift_size=scenario.pay_status_shift_size,
        rng=rng,
    )
    _apply_default_uplift(stressed, probability=scenario.default_uplift_probability, rng=rng)
    return stressed


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Calculate score PSI using quantile buckets from expected sample.

    Formula:
    PSI = sum((actual_pct - expected_pct) * ln(actual_pct / expected_pct))
    """

    expected_values = pd.to_numeric(expected, errors="coerce").dropna().to_numpy(dtype=float)
    actual_values = pd.to_numeric(actual, errors="coerce").dropna().to_numpy(dtype=float)
    if expected_values.size == 0 or actual_values.size == 0:
        return 0.0

    breakpoints = np.quantile(expected_values, np.linspace(0, 1, bins + 1))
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


def load_or_train_champion_model(
    model_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH,
    processed_data_path: str | Path = "data/processed/uci_credit_card_default_modelling.csv",
) -> Any:
    """Load champion model, or train if artefact is missing."""

    destination = Path(model_path)
    if destination.exists():
        with destination.open("rb") as file_handle:
            return pickle.load(file_handle)

    run_training(processed_data_path=processed_data_path, model_output_path=destination)
    with destination.open("rb") as file_handle:
        return pickle.load(file_handle)


def _evaluate_scores(target: pd.Series, scores: np.ndarray) -> dict[str, float | None]:
    """Evaluate key summary metrics relevant to stress overlays."""

    target_series = pd.to_numeric(target, errors="coerce").fillna(0).astype(int)
    ks_value = float(calculate_ks_statistic(target_series, scores))
    brier = float(brier_score_loss(target_series, scores))
    try:
        auc = float(roc_auc_score(target_series, scores))
    except ValueError:
        auc = None
    return {"roc_auc": auc, "ks_statistic": ks_value, "brier_score": brier}


def _score_psi_flag(psi_value: float) -> str:
    """Traffic-light score PSI interpretation."""

    if psi_value <= 0.10:
        return "GREEN"
    if psi_value <= 0.25:
        return "AMBER"
    return "RED"


def _build_summary_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build an interview-friendly stress summary table."""

    rows: list[dict[str, Any]] = []
    for result in results:
        rows.append(
            {
                "scenario": result["label"],
                "predicted_default_rate": result["predicted_default_rate"],
                "pd_uplift_bps_vs_baseline": result["pd_uplift_bps_vs_baseline"],
                "observed_default_rate": result["observed_default_rate"],
                "score_psi_vs_baseline": result["score_psi_vs_baseline"],
                "score_psi_flag": result["score_psi_flag"],
                "ks_statistic": result["key_metrics"]["ks_statistic"],
                "brier_score": result["key_metrics"]["brier_score"],
                "roc_auc": result["key_metrics"]["roc_auc"],
            }
        )
    return pd.DataFrame(rows)


def plot_predicted_default_rate_impact(summary_table: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot stressed predicted default rates by scenario."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.8))
    plt.bar(summary_table["scenario"], summary_table["predicted_default_rate"], color="#1f77b4")
    plt.ylabel("Predicted default rate")
    plt.title("Stress Impact on Predicted Default Rate")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def plot_score_distributions(
    score_by_scenario: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Plot score distribution overlays for baseline and stressed scenarios."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.8))
    for label, scores in score_by_scenario.items():
        plt.hist(scores, bins=35, alpha=0.35, density=True, label=label)
    plt.xlabel("Predicted PD score")
    plt.ylabel("Density")
    plt.title("Score Distribution Under Stress Scenarios")
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def run_stress_testing(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    processed_data_path: str | Path = "data/processed/uci_credit_card_default_modelling.csv",
    model_path: str | Path = DEFAULT_MODEL_OUTPUT_PATH,
    n_samples: int = 3_000,
    random_state: int = 42,
    metrics_output_path: str | Path = DEFAULT_METRICS_OUTPUT_PATH,
    table_output_path: str | Path = DEFAULT_TABLE_OUTPUT_PATH,
    pd_rate_figure_path: str | Path = DEFAULT_PD_RATE_FIGURE_PATH,
    score_distribution_figure_path: str | Path = DEFAULT_SCORE_DISTRIBUTION_FIGURE_PATH,
) -> dict[str, Any]:
    """Run stress testing on real-data baseline and configured scenarios."""

    scenarios = load_stress_scenarios(config_path=config_path)
    development_data = load_real_development_dataset(processed_data_path=processed_data_path)
    model = load_or_train_champion_model(model_path=model_path, processed_data_path=processed_data_path)

    baseline_sample = _sample_baseline_population(
        development_data=development_data,
        n_samples=n_samples,
        random_state=random_state,
    )
    baseline_features, baseline_target = split_features_target(baseline_sample, target_column=TARGET_COLUMN)
    baseline_scores = model.predict_proba(baseline_features)[:, 1]
    baseline_predicted_default_rate = float(np.mean(baseline_scores))
    baseline_observed_default_rate = float(pd.to_numeric(baseline_sample[TARGET_COLUMN], errors="coerce").mean())

    results: list[dict[str, Any]] = [
        {
            "name": "baseline",
            "label": "Baseline",
            "description": "Unstressed reference portfolio sample.",
            "variable_shifts": [],
            "predicted_default_rate": baseline_predicted_default_rate,
            "pd_uplift_bps_vs_baseline": 0.0,
            "observed_default_rate": baseline_observed_default_rate,
            "score_psi_vs_baseline": 0.0,
            "score_psi_flag": "GREEN",
            "key_metrics": _evaluate_scores(baseline_target, baseline_scores),
        }
    ]
    score_by_scenario: dict[str, np.ndarray] = {"Baseline": baseline_scores}

    for index, scenario in enumerate(scenarios):
        stressed_sample = apply_stress_scenario(
            baseline_sample=baseline_sample,
            scenario=scenario,
            random_state=random_state + index + 1,
        )
        stressed_features, stressed_target = split_features_target(stressed_sample, target_column=TARGET_COLUMN)
        stressed_scores = model.predict_proba(stressed_features)[:, 1]

        predicted_default_rate = float(np.mean(stressed_scores))
        observed_default_rate = float(pd.to_numeric(stressed_sample[TARGET_COLUMN], errors="coerce").mean())
        score_psi = calculate_psi(pd.Series(baseline_scores), pd.Series(stressed_scores))
        results.append(
            {
                "name": scenario.name,
                "label": scenario.label,
                "description": scenario.description,
                "variable_shifts": scenario.variable_shifts,
                "predicted_default_rate": predicted_default_rate,
                "pd_uplift_bps_vs_baseline": (predicted_default_rate - baseline_predicted_default_rate) * 10_000,
                "observed_default_rate": observed_default_rate,
                "score_psi_vs_baseline": score_psi,
                "score_psi_flag": _score_psi_flag(score_psi),
                "key_metrics": _evaluate_scores(stressed_target, stressed_scores),
            }
        )
        score_by_scenario[scenario.label] = stressed_scores

    summary_table = _build_summary_table(results)
    pd_rate_chart = plot_predicted_default_rate_impact(summary_table, output_path=pd_rate_figure_path)
    score_chart = plot_score_distributions(score_by_scenario=score_by_scenario, output_path=score_distribution_figure_path)

    payload: dict[str, Any] = {
        "config_path": str(config_path),
        "processed_data_path": str(processed_data_path),
        "sample_rows": int(len(baseline_sample)),
        "results": results,
        "summary_table": summary_table.to_dict(orient="records"),
        "figures": {
            "predicted_default_rate_impact": str(pd_rate_chart),
            "score_distributions": str(score_chart),
        },
    }

    metrics_destination = Path(metrics_output_path)
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    table_destination = Path(table_output_path)
    table_destination.parent.mkdir(parents=True, exist_ok=True)
    summary_table.to_csv(table_destination, index=False)

    print(f"[stress_testing] Stress metrics saved: {metrics_destination}")
    print(f"[stress_testing] Stress summary table saved: {table_destination}")
    return payload


def main() -> None:
    """Run stress testing from command line."""

    parser = argparse.ArgumentParser(
        description="Run stress testing scenarios on real UCI development sample."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to stress scenario config YAML.",
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default="data/processed/uci_credit_card_default_modelling.csv",
        help="Processed real development dataset path.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_OUTPUT_PATH),
        help="Champion model artefact path.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=3_000,
        help="Stress sample size drawn from real development population.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for sampling and stress perturbations.",
    )
    parser.add_argument(
        "--metrics-output",
        type=str,
        default=str(DEFAULT_METRICS_OUTPUT_PATH),
        help="JSON output path for stress metrics.",
    )
    args = parser.parse_args()

    run_stress_testing(
        config_path=args.config,
        processed_data_path=args.processed_data,
        model_path=args.model_path,
        n_samples=args.n_samples,
        random_state=args.random_state,
        metrics_output_path=args.metrics_output,
    )


if __name__ == "__main__":
    main()
