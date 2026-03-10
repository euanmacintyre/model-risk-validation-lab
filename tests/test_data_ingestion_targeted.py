"""Targeted tests for ingestion and preprocessing behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import model_risk_validation_lab.data_ingestion as data_ingestion
import model_risk_validation_lab.preprocessing as preprocessing


def test_combine_features_and_target_preserves_row_count_and_adds_one_target_column() -> None:
    """Combined frame should align rows and append exactly one target column."""

    features = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "x1": [20_000, 50_000, 80_000],
            "x2": [1, 2, 2],
        }
    )
    target = pd.DataFrame({"default payment next month": [1, 0, 1]})

    combined = data_ingestion.combine_features_and_target(features, target)

    assert combined.shape == (3, 4)
    assert "default payment next month" in combined.columns


def test_clean_credit_default_dataframe_renames_target_drops_id_and_drops_missing_target() -> None:
    """Cleaning should produce an integer `default_flag` target and remove ID."""

    raw = pd.DataFrame(
        {
            "ID": [10, 20, 30, 40],
            "x1": [10_000, 20_000, 30_000, 40_000],
            "default payment next month": [1, "0", np.nan, 1],
        }
    )

    cleaned = data_ingestion.clean_credit_default_dataframe(raw)

    assert "ID" not in cleaned.columns
    assert "default_flag" in cleaned.columns
    assert cleaned.shape[0] == 3  # one row with missing target is removed
    assert cleaned["default_flag"].dtype.kind in {"i", "u"}
    assert set(cleaned["default_flag"].unique()) <= {0, 1}


def test_prepare_modelling_dataframe_outputs_numeric_frame_and_preserves_target() -> None:
    """Modelling copy should be numeric-only with integer target."""

    clean_raw = pd.DataFrame(
        {
            "x1": ["10000", "12000", "15000"],
            "x2": [1, 2, 1],
            "default_flag": [0, 1, 0],
        }
    )

    modelling = data_ingestion.prepare_modelling_dataframe(clean_raw)

    assert modelling.shape == clean_raw.shape
    assert modelling["default_flag"].dtype.kind in {"i", "u"}
    assert all(pd.api.types.is_numeric_dtype(modelling[column]) for column in modelling.columns)


def test_split_features_target_excludes_default_flag() -> None:
    """Feature matrix should exclude target and preserve row count."""

    data = pd.DataFrame(
        {
            "x1": [10_000, 20_000, 30_000],
            "x2": [1, 2, 2],
            "default_flag": [0, 1, 0],
        }
    )

    features, target = preprocessing.split_features_target(data)

    assert features.shape == (3, 2)
    assert "default_flag" not in features.columns
    assert target.tolist() == [0, 1, 0]


def test_build_preprocessor_from_data_returns_transformed_matrix_with_expected_rows() -> None:
    """Preprocessor should transform without dropping rows."""

    data = pd.DataFrame(
        {
            "limit_bal": [20_000, 50_000, 80_000, 100_000],
            "sex": [1, 2, 1, 2],
            "education": [2, 1, 3, 2],
            "marriage": [1, 2, 1, 2],
            "age": [24, 45, 37, 29],
            "pay_0": [2, -1, 0, 1],
            "pay_2": [2, 0, 0, 1],
            "pay_3": [-1, 0, 0, 1],
            "pay_4": [-1, 0, 0, 1],
            "pay_5": [-2, 0, 0, 0],
            "pay_6": [-2, 0, 0, 0],
            "bill_amt1": [3_912, 2_682, 29_239, 46_990],
            "pay_amt1": [0, 0, 1_518, 2_000],
            "default_flag": [1, 1, 0, 0],
        }
    )

    model_frame = data.drop(columns=["default_flag"])
    preprocessor = preprocessing.build_preprocessor_from_data(data)
    transformed = preprocessor.fit_transform(model_frame)

    assert transformed.shape[0] == len(data)
    assert transformed.shape[1] > 0
    assert np.isfinite(np.asarray(transformed, dtype=float)).all()
