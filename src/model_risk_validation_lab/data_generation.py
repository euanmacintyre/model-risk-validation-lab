"""Synthetic and monitoring sample generation utilities.

This module now has two roles:
1. Preserve the original synthetic generator for backward compatibility.
2. Provide monitoring-focused sample creation derived from the real processed
   UCI development dataset (preferred for model risk monitoring exercises).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from model_risk_validation_lab.data_ingestion import (
    DEFAULT_PROCESSED_OUTPUT_PATH,
    ingest_uci_default_credit_data,
)

DEFAULT_PROCESSED_OUTPUT_DIR = Path("data/processed")
DEFAULT_MONITORING_OUTPUT_DIR = Path("data/monitoring")
# Kept for backward compatibility with older calls.
DEFAULT_OUTPUT_DIR = DEFAULT_PROCESSED_OUTPUT_DIR
DEFAULT_MONITORING_BASE_DATA_PATH = DEFAULT_PROCESSED_OUTPUT_PATH
DatasetKind = Literal["development", "validation", "monitoring"]
MonitoringScenario = Literal["mild_drift", "recession_like", "leverage_shock"]

PAY_STATUS_CANDIDATES = [["pay_0", "x6"], ["pay_2", "x7"], ["pay_3", "x8"], ["pay_4", "x9"], ["pay_5", "x10"], ["pay_6", "x11"]]
BILL_AMOUNT_CANDIDATES = [
    ["bill_amt1", "x12"],
    ["bill_amt2", "x13"],
    ["bill_amt3", "x14"],
    ["bill_amt4", "x15"],
    ["bill_amt5", "x16"],
    ["bill_amt6", "x17"],
]
PAYMENT_AMOUNT_CANDIDATES = [
    ["pay_amt1", "x18"],
    ["pay_amt2", "x19"],
    ["pay_amt3", "x20"],
    ["pay_amt4", "x21"],
    ["pay_amt5", "x22"],
    ["pay_amt6", "x23"],
]
LIMIT_BAL_CANDIDATES = ["limit_bal", "x1"]


@dataclass(frozen=True)
class DataGenerationConfig:
    """Configuration for synthetic retail credit data generation."""

    n_samples: int = 5_000
    random_state: int = 42
    base_default_rate: float = 0.08


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Convert linear scores into probabilities."""

    return 1.0 / (1.0 + np.exp(-values))


def _logit(probabilities: np.ndarray | float) -> np.ndarray | float:
    """Convert probabilities into logits with numerical clipping."""

    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _build_feature_frame(
    n_samples: int,
    rng: np.random.Generator,
    monitoring_shift: bool,
) -> pd.DataFrame:
    """Generate a legacy synthetic feature table."""

    age_years = rng.integers(21, 70, size=n_samples)
    annual_income = rng.normal(56_000, 19_000, size=n_samples).clip(18_000, 180_000)
    loan_amount = rng.normal(16_000, 7_500, size=n_samples).clip(1_000, 60_000)
    loan_tenure_months = rng.choice(
        [12, 24, 36, 48, 60], size=n_samples, p=[0.18, 0.24, 0.32, 0.17, 0.09]
    )
    credit_utilization = rng.beta(2.3, 3.7, size=n_samples)
    debt_to_income = (rng.beta(2.1, 4.4, size=n_samples) * 0.90).clip(0.01, 0.99)
    delinquencies_12m = rng.poisson(0.35, size=n_samples).clip(0, 8)
    years_at_employer = rng.normal(6.0, 4.0, size=n_samples).clip(0, 35)
    num_open_trades = rng.poisson(5.5, size=n_samples).clip(0, 20)
    recent_inquiries_6m = rng.poisson(1.2, size=n_samples).clip(0, 10)

    if monitoring_shift:
        annual_income = (annual_income * 0.94).clip(15_000, 170_000)
        credit_utilization = (credit_utilization + 0.05).clip(0.0, 0.99)
        debt_to_income = (debt_to_income + 0.04).clip(0.01, 0.99)
        delinquencies_12m = (delinquencies_12m + rng.binomial(1, 0.35, size=n_samples)).clip(0, 10)
        recent_inquiries_6m = (
            recent_inquiries_6m + rng.binomial(1, 0.30, size=n_samples)
        ).clip(0, 12)

    return pd.DataFrame(
        {
            "age_years": age_years,
            "annual_income": annual_income,
            "loan_amount": loan_amount,
            "loan_tenure_months": loan_tenure_months,
            "credit_utilization": credit_utilization,
            "debt_to_income": debt_to_income,
            "delinquencies_12m": delinquencies_12m,
            "years_at_employer": years_at_employer,
            "num_open_trades": num_open_trades,
            "recent_inquiries_6m": recent_inquiries_6m,
        }
    )


def _calculate_default_probability(
    features: pd.DataFrame,
    base_default_rate: float,
    monitoring_shift: bool,
) -> np.ndarray:
    """Calculate calibrated default probability for legacy synthetic samples."""

    loan_to_income = features["loan_amount"] / features["annual_income"]

    raw_score = (
        -2.90
        + 1.05 * features["credit_utilization"]
        + 1.30 * features["debt_to_income"]
        + 1.05 * loan_to_income
        + 0.38 * features["delinquencies_12m"]
        + 0.03 * features["num_open_trades"]
        + 0.09 * features["recent_inquiries_6m"]
        - 0.016 * (features["age_years"] - 40)
        - 0.030 * features["years_at_employer"]
    ).to_numpy(copy=True)

    if monitoring_shift:
        raw_score += 0.20

    raw_pd = _sigmoid(raw_score)
    target_default_rate = base_default_rate * (1.20 if monitoring_shift else 1.00)
    target_default_rate = float(np.clip(target_default_rate, 0.01, 0.40))

    calibration_offset = float(_logit(target_default_rate) - _logit(raw_pd.mean()))
    calibrated_pd = _sigmoid(raw_score + calibration_offset)
    return np.clip(calibrated_pd, 1e-4, 1.0 - 1e-4)


def generate_synthetic_credit_data(
    config: DataGenerationConfig | None = None,
    dataset_kind: DatasetKind = "development",
) -> pd.DataFrame:
    """Generate one legacy synthetic retail credit dataset.

    This function is preserved for backward compatibility and project demos.
    """

    cfg = config or DataGenerationConfig()
    if cfg.n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if not 0.0 < cfg.base_default_rate < 1.0:
        raise ValueError("base_default_rate must be between 0 and 1.")
    if dataset_kind not in {"development", "validation", "monitoring"}:
        raise ValueError("dataset_kind must be one of: development, validation, monitoring.")

    monitoring_shift = dataset_kind == "monitoring"
    rng = np.random.default_rng(cfg.random_state)

    features = _build_feature_frame(cfg.n_samples, rng=rng, monitoring_shift=monitoring_shift)
    default_probability = _calculate_default_probability(
        features=features,
        base_default_rate=cfg.base_default_rate,
        monitoring_shift=monitoring_shift,
    )
    default_flag = rng.binomial(1, default_probability, size=cfg.n_samples).astype(int)

    return features.assign(default_flag=default_flag)


def _save_dataset(data: pd.DataFrame, output_dir: str | Path, filename: str) -> Path:
    """Save a dataset as CSV and return the output path."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / filename
    data.to_csv(output_path, index=False)
    return output_path


def load_real_development_dataset(
    processed_data_path: str | Path = DEFAULT_MONITORING_BASE_DATA_PATH,
) -> pd.DataFrame:
    """Load real processed development data used as monitoring baseline."""

    dataset_path = Path(processed_data_path)
    if dataset_path.exists():
        print(f"[data_generation] Loading real baseline dataset from: {dataset_path}")
        data = pd.read_csv(dataset_path)
    else:
        print(
            "[data_generation] Real baseline dataset not found. "
            "Running ingestion to prepare the processed dataset..."
        )
        data = ingest_uci_default_credit_data(processed_output_path=dataset_path)

    if "default_flag" not in data.columns:
        raise ValueError("Real baseline dataset must include 'default_flag'.")
    return data


def _sample_base_population(
    base_data: pd.DataFrame,
    n_samples: int | None,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample a baseline population from real development data."""

    if base_data.empty:
        raise ValueError("Base dataset is empty.")

    sample_size = n_samples if n_samples is not None else len(base_data)
    if sample_size <= 0:
        raise ValueError("n_samples must be positive.")

    replace = sample_size > len(base_data)
    random_seed = int(rng.integers(0, 1_000_000_000))
    return base_data.sample(n=sample_size, replace=replace, random_state=random_seed).reset_index(drop=True)


def _scale_columns(
    data: pd.DataFrame,
    columns: list[str],
    multiplier: float,
    lower_bound: float = 0.0,
) -> None:
    """Scale selected numeric columns in place."""

    for column in columns:
        if column in data.columns:
            data[column] = (pd.to_numeric(data[column], errors="coerce") * multiplier).clip(lower=lower_bound)


def _resolve_columns(data: pd.DataFrame, candidate_groups: list[list[str]] | list[str]) -> list[str]:
    """Resolve available columns from candidate names."""

    if candidate_groups and isinstance(candidate_groups[0], str):
        return [column for column in candidate_groups if column in data.columns]  # type: ignore[arg-type]

    resolved: list[str] = []
    for group in candidate_groups:  # type: ignore[assignment]
        selected = next((name for name in group if name in data.columns), None)
        if selected is not None:
            resolved.append(selected)
    return resolved


def _apply_pay_status_shift(
    data: pd.DataFrame,
    columns: list[str],
    rng: np.random.Generator,
    probability: float,
    shift: int = 1,
) -> None:
    """Increase delinquency status codes for a fraction of accounts."""

    for column in columns:
        if column in data.columns:
            base_values = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)
            shift_flags = rng.binomial(1, probability, size=len(data))
            data[column] = (base_values + shift * shift_flags).clip(lower=-2, upper=9).astype(int)


def _apply_default_uplift(
    data: pd.DataFrame,
    rng: np.random.Generator,
    uplift_probability: float,
) -> None:
    """Increase default frequency by flipping a portion of non-default rows."""

    if "default_flag" not in data.columns:
        return

    target = pd.to_numeric(data["default_flag"], errors="coerce").fillna(0).astype(int).to_numpy(copy=True)
    non_default_mask = target == 0
    non_default_count = int(non_default_mask.sum())
    if non_default_count == 0:
        data["default_flag"] = target
        return

    flip_flags = rng.binomial(1, uplift_probability, size=non_default_count).astype(bool)
    target[non_default_mask] = np.where(flip_flags, 1, 0)
    data["default_flag"] = target.astype(int)


def _apply_monitoring_shocks(
    data: pd.DataFrame,
    rng: np.random.Generator,
    scenario: MonitoringScenario,
) -> pd.DataFrame:
    """Apply transparent scenario shocks for monitoring sample creation."""

    shocked = data.copy()
    bill_columns = _resolve_columns(shocked, BILL_AMOUNT_CANDIDATES)
    payment_columns = _resolve_columns(shocked, PAYMENT_AMOUNT_CANDIDATES)
    pay_status_columns = _resolve_columns(shocked, PAY_STATUS_CANDIDATES)
    limit_bal_columns = _resolve_columns(shocked, LIMIT_BAL_CANDIDATES)

    if scenario == "mild_drift":
        _scale_columns(shocked, bill_columns, multiplier=1.05)
        _scale_columns(shocked, payment_columns, multiplier=0.95)
        _scale_columns(shocked, limit_bal_columns, multiplier=0.97, lower_bound=1_000.0)
        _apply_pay_status_shift(shocked, columns=pay_status_columns, rng=rng, probability=0.10, shift=1)
        _apply_default_uplift(shocked, rng=rng, uplift_probability=0.01)
        return shocked

    if scenario == "recession_like":
        _scale_columns(shocked, bill_columns, multiplier=1.20)
        _scale_columns(shocked, payment_columns, multiplier=0.75)
        _scale_columns(shocked, limit_bal_columns, multiplier=0.90, lower_bound=1_000.0)
        _apply_pay_status_shift(shocked, columns=pay_status_columns, rng=rng, probability=0.30, shift=1)
        _apply_default_uplift(shocked, rng=rng, uplift_probability=0.06)
        return shocked

    if scenario == "leverage_shock":
        _scale_columns(shocked, bill_columns, multiplier=1.35)
        _scale_columns(shocked, payment_columns, multiplier=0.70)
        _scale_columns(shocked, limit_bal_columns, multiplier=0.95, lower_bound=1_000.0)
        _apply_pay_status_shift(shocked, columns=pay_status_columns, rng=rng, probability=0.20, shift=1)
        _apply_default_uplift(shocked, rng=rng, uplift_probability=0.04)
        return shocked

    raise ValueError(f"Unsupported monitoring scenario: {scenario}")


def create_mild_drift_sample(
    base_data: pd.DataFrame,
    n_samples: int | None = 2_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a monitoring sample with mild portfolio drift."""

    rng = np.random.default_rng(random_state)
    sampled = _sample_base_population(base_data, n_samples=n_samples, rng=rng)
    return _apply_monitoring_shocks(sampled, rng=rng, scenario="mild_drift")


def create_recession_like_sample(
    base_data: pd.DataFrame,
    n_samples: int | None = 2_000,
    random_state: int = 43,
) -> pd.DataFrame:
    """Create a recession-like monitoring sample with broader credit stress."""

    rng = np.random.default_rng(random_state)
    sampled = _sample_base_population(base_data, n_samples=n_samples, rng=rng)
    return _apply_monitoring_shocks(sampled, rng=rng, scenario="recession_like")


def create_leverage_shock_sample(
    base_data: pd.DataFrame,
    n_samples: int | None = 2_000,
    random_state: int = 44,
) -> pd.DataFrame:
    """Create a leverage shock monitoring sample with higher balance pressure."""

    rng = np.random.default_rng(random_state)
    sampled = _sample_base_population(base_data, n_samples=n_samples, rng=rng)
    return _apply_monitoring_shocks(sampled, rng=rng, scenario="leverage_shock")


def create_monitoring_samples_from_real_dataset(
    processed_data_path: str | Path = DEFAULT_MONITORING_BASE_DATA_PATH,
    output_dir: str | Path = DEFAULT_MONITORING_OUTPUT_DIR,
    n_samples: int = 2_000,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create and save standard monitoring scenario samples from real data."""

    base_data = load_real_development_dataset(processed_data_path=processed_data_path)
    mild_drift = create_mild_drift_sample(base_data, n_samples=n_samples, random_state=random_state)
    recession_like = create_recession_like_sample(base_data, n_samples=n_samples, random_state=random_state + 1)
    leverage_shock = create_leverage_shock_sample(base_data, n_samples=n_samples, random_state=random_state + 2)

    _save_dataset(mild_drift, output_dir, "monitoring_mild_drift.csv")
    _save_dataset(recession_like, output_dir, "monitoring_recession_like.csv")
    _save_dataset(leverage_shock, output_dir, "monitoring_leverage_shock.csv")

    return {
        "mild_drift": mild_drift,
        "recession_like": recession_like,
        "leverage_shock": leverage_shock,
    }


def create_development_dataset(
    n_samples: int = 6_000,
    random_state: int = 42,
    base_default_rate: float = 0.08,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Create and save a legacy synthetic development sample."""

    data = generate_synthetic_credit_data(
        DataGenerationConfig(
            n_samples=n_samples,
            random_state=random_state,
            base_default_rate=base_default_rate,
        ),
        dataset_kind="development",
    )
    _save_dataset(data, output_dir, "development_dataset.csv")
    return data


def create_validation_dataset(
    n_samples: int = 2_000,
    random_state: int = 43,
    base_default_rate: float = 0.08,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Create and save a legacy synthetic validation sample."""

    data = generate_synthetic_credit_data(
        DataGenerationConfig(
            n_samples=n_samples,
            random_state=random_state,
            base_default_rate=base_default_rate,
        ),
        dataset_kind="validation",
    )
    _save_dataset(data, output_dir, "validation_dataset.csv")
    return data


def create_monitoring_dataset(
    n_samples: int = 2_000,
    random_state: int = 44,
    base_default_rate: float = 0.08,
    output_dir: str | Path = DEFAULT_MONITORING_OUTPUT_DIR,
    processed_data_path: str | Path = DEFAULT_MONITORING_BASE_DATA_PATH,
    fallback_to_synthetic: bool = True,
) -> pd.DataFrame:
    """Create and save a default monitoring sample.

    The preferred path is a mild drift sample derived from real processed data.
    For backward compatibility, synthetic fallback remains available.
    """

    try:
        base_data = load_real_development_dataset(processed_data_path=processed_data_path)
        data = create_mild_drift_sample(base_data, n_samples=n_samples, random_state=random_state)
        _save_dataset(data, output_dir, "monitoring_dataset.csv")
        return data
    except Exception as exc:
        if not fallback_to_synthetic:
            raise
        print(
            "[data_generation] Could not build real-data monitoring sample. "
            f"Falling back to synthetic monitoring sample. Reason: {exc}"
        )
        data = generate_synthetic_credit_data(
            DataGenerationConfig(
                n_samples=n_samples,
                random_state=random_state,
                base_default_rate=base_default_rate,
            ),
            dataset_kind="monitoring",
        )
        _save_dataset(data, output_dir, "monitoring_dataset.csv")
        return data


def create_all_datasets(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    monitoring_output_dir: str | Path | None = None,
    random_state: int = 42,
    development_rows: int = 6_000,
    validation_rows: int = 2_000,
    monitoring_rows: int = 2_000,
    base_default_rate: float = 0.08,
    monitoring_source: Literal["real", "synthetic"] = "real",
    processed_data_path: str | Path = DEFAULT_MONITORING_BASE_DATA_PATH,
) -> dict[str, pd.DataFrame]:
    """Create and save development, validation, and monitoring datasets.

    Development/validation remain synthetic for compatibility.
    Monitoring can be sourced from real-data drift samples (preferred) or
    synthetic fallback.
    """

    development = create_development_dataset(
        n_samples=development_rows,
        random_state=random_state,
        base_default_rate=base_default_rate,
        output_dir=output_dir,
    )
    validation = create_validation_dataset(
        n_samples=validation_rows,
        random_state=random_state + 1,
        base_default_rate=base_default_rate,
        output_dir=output_dir,
    )
    if monitoring_output_dir is None:
        # Keep backwards compatibility for custom output dirs used in tests;
        # default project layout stores monitoring samples under data/monitoring.
        monitoring_dir = (
            output_dir
            if Path(output_dir) != DEFAULT_PROCESSED_OUTPUT_DIR
            else DEFAULT_MONITORING_OUTPUT_DIR
        )
    else:
        monitoring_dir = Path(monitoring_output_dir)

    if monitoring_source == "real":
        monitoring = create_monitoring_dataset(
            n_samples=monitoring_rows,
            random_state=random_state + 2,
            base_default_rate=base_default_rate,
            output_dir=monitoring_dir,
            processed_data_path=processed_data_path,
            fallback_to_synthetic=True,
        )
    elif monitoring_source == "synthetic":
        monitoring = generate_synthetic_credit_data(
            DataGenerationConfig(
                n_samples=monitoring_rows,
                random_state=random_state + 2,
                base_default_rate=base_default_rate,
            ),
            dataset_kind="monitoring",
        )
        _save_dataset(monitoring, monitoring_dir, "monitoring_dataset.csv")
    else:
        raise ValueError("monitoring_source must be 'real' or 'synthetic'.")

    return {
        "development": development,
        "validation": validation,
        "monitoring": monitoring,
    }


__all__ = [
    "DataGenerationConfig",
    "create_all_datasets",
    "create_development_dataset",
    "create_leverage_shock_sample",
    "create_mild_drift_sample",
    "create_monitoring_dataset",
    "create_monitoring_samples_from_real_dataset",
    "create_recession_like_sample",
    "create_validation_dataset",
    "generate_synthetic_credit_data",
    "load_real_development_dataset",
]
