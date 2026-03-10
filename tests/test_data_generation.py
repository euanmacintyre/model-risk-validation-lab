"""Tests for synthetic data generation."""

from __future__ import annotations

from model_risk_validation_lab.data_generation import (
    DataGenerationConfig,
    create_all_datasets,
    generate_synthetic_credit_data,
)


def test_generate_synthetic_credit_data_shape_and_columns() -> None:
    """Generated dataset should contain expected fields and binary target."""

    config = DataGenerationConfig(n_samples=1_000, random_state=7, base_default_rate=0.10)
    data = generate_synthetic_credit_data(config)

    expected_columns = {
        "age_years",
        "annual_income",
        "loan_amount",
        "loan_tenure_months",
        "credit_utilization",
        "debt_to_income",
        "delinquencies_12m",
        "years_at_employer",
        "num_open_trades",
        "recent_inquiries_6m",
        "default_flag",
    }

    assert expected_columns == set(data.columns)
    assert len(data) == 1_000
    assert data["default_flag"].isin([0, 1]).all()


def test_generated_default_rate_is_reasonable() -> None:
    """Observed default rate should remain in a realistic range for the exercise."""

    data = generate_synthetic_credit_data(DataGenerationConfig(n_samples=2_000, random_state=11))
    default_rate = float(data["default_flag"].mean())
    assert 0.03 < default_rate < 0.20


def test_create_all_datasets_saves_csv_outputs(tmp_path) -> None:
    """Development, validation, and monitoring datasets should be saved as CSV."""

    datasets = create_all_datasets(
        output_dir=tmp_path,
        random_state=100,
        development_rows=120,
        validation_rows=80,
        monitoring_rows=60,
    )

    assert set(datasets.keys()) == {"development", "validation", "monitoring"}
    assert (tmp_path / "development_dataset.csv").exists()
    assert (tmp_path / "validation_dataset.csv").exists()
    assert (tmp_path / "monitoring_dataset.csv").exists()
