"""Tests for preprocessing behavior on UCI-style credit data."""

from __future__ import annotations

import pandas as pd

from model_risk_validation_lab.preprocessing import (
    build_preprocessor_from_data,
    get_numeric_and_categorical_columns,
)


def test_uci_columns_are_grouped_into_numeric_and_categorical() -> None:
    """UCI status and demographic code columns should be treated as categorical."""

    data = pd.DataFrame(
        {
            "limit_bal": [20_000, 50_000, 80_000],
            "sex": [1, 2, 2],
            "education": [2, 1, 3],
            "marriage": [1, 2, 1],
            "age": [24, 45, 37],
            "pay_0": [2, -1, 0],
            "pay_2": [2, 0, 0],
            "pay_3": [-1, 0, 0],
            "pay_4": [-1, 0, 0],
            "pay_5": [-2, 0, 0],
            "pay_6": [-2, 0, 0],
            "bill_amt1": [3_912, 2_682, 29_239],
            "bill_amt2": [3_102, 1_725, 14_027],
            "bill_amt3": [689, 2_682, 13_531],
            "bill_amt4": [0, 3_272, 14_338],
            "bill_amt5": [0, 3_455, 14_369],
            "bill_amt6": [0, 3_261, 15_567],
            "pay_amt1": [0, 0, 1_518],
            "pay_amt2": [689, 1_000, 1_500],
            "pay_amt3": [0, 1_000, 1_000],
            "pay_amt4": [0, 1_000, 1_000],
            "pay_amt5": [0, 0, 1_000],
            "pay_amt6": [0, 2_000, 5_000],
            "default_flag": [1, 1, 0],
        }
    )

    numeric_columns, categorical_columns = get_numeric_and_categorical_columns(data)

    expected_categorical = {"sex", "education", "marriage", "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"}
    assert set(categorical_columns) == expected_categorical
    assert "default_flag" not in numeric_columns
    assert "default_flag" not in categorical_columns


def test_preprocessor_from_data_runs_on_uci_style_frame() -> None:
    """Combined preprocessor should fit-transform without errors."""

    data = pd.DataFrame(
        {
            "limit_bal": [20_000, 50_000, 80_000, 120_000],
            "sex": [1, 2, 2, 1],
            "education": [2, 1, 3, 2],
            "marriage": [1, 2, 1, 2],
            "age": [24, 45, 37, 29],
            "pay_0": [2, -1, 0, 0],
            "pay_2": [2, 0, 0, 0],
            "pay_3": [-1, 0, 0, 0],
            "pay_4": [-1, 0, 0, 0],
            "pay_5": [-2, 0, 0, 0],
            "pay_6": [-2, 0, 0, 0],
            "bill_amt1": [3_912, 2_682, 29_239, 46_990],
            "bill_amt2": [3_102, 1_725, 14_027, 48_291],
            "bill_amt3": [689, 2_682, 13_531, 49_231],
            "bill_amt4": [0, 3_272, 14_338, 28_950],
            "bill_amt5": [0, 3_455, 14_369, 27_908],
            "bill_amt6": [0, 3_261, 15_567, 27_112],
            "pay_amt1": [0, 0, 1_518, 2_000],
            "pay_amt2": [689, 1_000, 1_500, 2_015],
            "pay_amt3": [0, 1_000, 1_000, 1_200],
            "pay_amt4": [0, 1_000, 1_000, 1_100],
            "pay_amt5": [0, 0, 1_000, 1_069],
            "pay_amt6": [0, 2_000, 5_000, 1_000],
            "default_flag": [1, 1, 0, 0],
        }
    )

    preprocessor = build_preprocessor_from_data(data)
    transformed = preprocessor.fit_transform(data.drop(columns=["default_flag"]))

    assert transformed.shape[0] == len(data)
    assert transformed.shape[1] > 0
