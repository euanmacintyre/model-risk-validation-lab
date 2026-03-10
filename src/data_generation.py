"""Synthetic dataset generation for retail credit PD model validation.

Data dictionary (short):
- age_years: Borrower age in years.
- annual_income: Annual gross income in local currency.
- loan_amount: Approved loan principal.
- loan_tenure_months: Loan term in months.
- credit_utilization: Revolving utilization ratio in [0, 1].
- debt_to_income: Debt-to-income ratio in [0, 1].
- delinquencies_12m: Number of delinquency events in last 12 months.
- years_at_employer: Borrower tenure with current employer.
- num_open_trades: Number of currently open credit trades.
- recent_inquiries_6m: Credit bureau inquiries in the last 6 months.
- default_flag: Binary target, where 1 indicates default in performance window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

DEFAULT_OUTPUT_DIR = Path("data/processed")
DatasetKind = Literal["development", "validation", "monitoring"]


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
    """Generate a feature table with simple but plausible credit drivers."""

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
    """Calculate calibrated default probability from feature inputs."""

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
    """Generate one synthetic retail credit dataset with 10 borrower features."""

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


def create_development_dataset(
    n_samples: int = 6_000,
    random_state: int = 42,
    base_default_rate: float = 0.08,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Create and save the development sample."""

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
    """Create and save the validation sample."""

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
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Create and save the monitoring sample with mild distribution drift."""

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
    random_state: int = 42,
    development_rows: int = 6_000,
    validation_rows: int = 2_000,
    monitoring_rows: int = 2_000,
    base_default_rate: float = 0.08,
) -> dict[str, pd.DataFrame]:
    """Create and save development, validation, and monitoring datasets."""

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
    monitoring = create_monitoring_dataset(
        n_samples=monitoring_rows,
        random_state=random_state + 2,
        base_default_rate=base_default_rate,
        output_dir=output_dir,
    )
    return {
        "development": development,
        "validation": validation,
        "monitoring": monitoring,
    }


__all__ = [
    "DataGenerationConfig",
    "create_all_datasets",
    "create_development_dataset",
    "create_monitoring_dataset",
    "create_validation_dataset",
    "generate_synthetic_credit_data",
]
