"""Tests for real-data-derived monitoring sample generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model_risk_validation_lab.data_generation import (
    create_leverage_shock_sample,
    create_mild_drift_sample,
    create_monitoring_dataset,
    create_monitoring_samples_from_real_dataset,
    create_recession_like_sample,
)


def _build_real_like_base_data(n_rows: int = 2_000, random_state: int = 101) -> pd.DataFrame:
    """Build a compact UCI-like base dataset for monitoring sample tests."""

    rng = np.random.default_rng(random_state)
    return pd.DataFrame(
        {
            "limit_bal": rng.integers(10_000, 220_000, size=n_rows),
            "sex": rng.integers(1, 3, size=n_rows),
            "education": rng.integers(1, 5, size=n_rows),
            "marriage": rng.integers(1, 4, size=n_rows),
            "age": rng.integers(21, 70, size=n_rows),
            "pay_0": rng.integers(-2, 4, size=n_rows),
            "pay_2": rng.integers(-2, 4, size=n_rows),
            "pay_3": rng.integers(-2, 4, size=n_rows),
            "pay_4": rng.integers(-2, 4, size=n_rows),
            "pay_5": rng.integers(-2, 4, size=n_rows),
            "pay_6": rng.integers(-2, 4, size=n_rows),
            "bill_amt1": rng.integers(0, 120_000, size=n_rows),
            "bill_amt2": rng.integers(0, 120_000, size=n_rows),
            "bill_amt3": rng.integers(0, 120_000, size=n_rows),
            "bill_amt4": rng.integers(0, 120_000, size=n_rows),
            "bill_amt5": rng.integers(0, 120_000, size=n_rows),
            "bill_amt6": rng.integers(0, 120_000, size=n_rows),
            "pay_amt1": rng.integers(0, 60_000, size=n_rows),
            "pay_amt2": rng.integers(0, 60_000, size=n_rows),
            "pay_amt3": rng.integers(0, 60_000, size=n_rows),
            "pay_amt4": rng.integers(0, 60_000, size=n_rows),
            "pay_amt5": rng.integers(0, 60_000, size=n_rows),
            "pay_amt6": rng.integers(0, 60_000, size=n_rows),
            "default_flag": rng.binomial(1, 0.22, size=n_rows),
        }
    )


def _build_real_like_x_schema_data(n_rows: int = 2_000, random_state: int = 121) -> pd.DataFrame:
    """Build UCI-like data using x1..x23 schema."""

    rng = np.random.default_rng(random_state)
    return pd.DataFrame(
        {
            "x1": rng.integers(10_000, 220_000, size=n_rows),
            "x2": rng.integers(1, 3, size=n_rows),
            "x3": rng.integers(1, 5, size=n_rows),
            "x4": rng.integers(1, 4, size=n_rows),
            "x5": rng.integers(21, 70, size=n_rows),
            "x6": rng.integers(-2, 4, size=n_rows),
            "x7": rng.integers(-2, 4, size=n_rows),
            "x8": rng.integers(-2, 4, size=n_rows),
            "x9": rng.integers(-2, 4, size=n_rows),
            "x10": rng.integers(-2, 4, size=n_rows),
            "x11": rng.integers(-2, 4, size=n_rows),
            "x12": rng.integers(0, 120_000, size=n_rows),
            "x13": rng.integers(0, 120_000, size=n_rows),
            "x14": rng.integers(0, 120_000, size=n_rows),
            "x15": rng.integers(0, 120_000, size=n_rows),
            "x16": rng.integers(0, 120_000, size=n_rows),
            "x17": rng.integers(0, 120_000, size=n_rows),
            "x18": rng.integers(0, 60_000, size=n_rows),
            "x19": rng.integers(0, 60_000, size=n_rows),
            "x20": rng.integers(0, 60_000, size=n_rows),
            "x21": rng.integers(0, 60_000, size=n_rows),
            "x22": rng.integers(0, 60_000, size=n_rows),
            "x23": rng.integers(0, 60_000, size=n_rows),
            "default_flag": rng.binomial(1, 0.22, size=n_rows),
        }
    )


def test_monitoring_scenarios_keep_columns_and_raise_default_rate() -> None:
    """Scenario samples should preserve schema and increase default stress."""

    base_data = _build_real_like_base_data()
    base_default_rate = float(base_data["default_flag"].mean())

    mild = create_mild_drift_sample(base_data, n_samples=len(base_data), random_state=12)
    recession = create_recession_like_sample(base_data, n_samples=len(base_data), random_state=13)
    leverage = create_leverage_shock_sample(base_data, n_samples=len(base_data), random_state=14)

    assert set(mild.columns) == set(base_data.columns)
    assert set(recession.columns) == set(base_data.columns)
    assert set(leverage.columns) == set(base_data.columns)

    assert float(mild["default_flag"].mean()) >= base_default_rate
    assert float(recession["default_flag"].mean()) >= base_default_rate
    assert float(leverage["default_flag"].mean()) >= base_default_rate


def test_monitoring_scenarios_apply_shifts_on_x_schema() -> None:
    """Scenario logic should also work for x1..x23 schema."""

    base_data = _build_real_like_x_schema_data()
    recession = create_recession_like_sample(base_data, n_samples=len(base_data), random_state=41)

    assert set(recession.columns) == set(base_data.columns)
    assert float(recession["x12"].mean()) > float(base_data["x12"].mean())
    assert float(recession["x18"].mean()) < float(base_data["x18"].mean())


def test_create_monitoring_samples_from_real_dataset_saves_outputs(tmp_path: Path) -> None:
    """Real-data-derived monitoring helper should save all three scenario files."""

    base_data = _build_real_like_base_data(n_rows=500)
    processed_path = tmp_path / "processed_real.csv"
    base_data.to_csv(processed_path, index=False)

    samples = create_monitoring_samples_from_real_dataset(
        processed_data_path=processed_path,
        output_dir=tmp_path,
        n_samples=200,
        random_state=21,
    )

    assert set(samples.keys()) == {"mild_drift", "recession_like", "leverage_shock"}
    assert (tmp_path / "monitoring_mild_drift.csv").exists()
    assert (tmp_path / "monitoring_recession_like.csv").exists()
    assert (tmp_path / "monitoring_leverage_shock.csv").exists()


def test_create_monitoring_dataset_prefers_real_baseline_when_available(tmp_path: Path) -> None:
    """Default monitoring dataset should be derived from provided real baseline."""

    base_data = _build_real_like_base_data(n_rows=600)
    processed_path = tmp_path / "processed_real.csv"
    base_data.to_csv(processed_path, index=False)

    monitoring_data = create_monitoring_dataset(
        n_samples=150,
        random_state=17,
        output_dir=tmp_path,
        processed_data_path=processed_path,
        fallback_to_synthetic=False,
    )

    assert len(monitoring_data) == 150
    assert "limit_bal" in monitoring_data.columns
    assert (tmp_path / "monitoring_dataset.csv").exists()
