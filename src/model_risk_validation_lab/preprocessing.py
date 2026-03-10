"""Preprocessing helpers for PD model training and evaluation."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "default_flag"


def split_features_target(
    data: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Split model inputs and target from a prepared dataset."""

    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in data.")

    feature_frame = data.drop(columns=[target_column]).copy()
    target_series = data[target_column].astype(int).copy()
    return feature_frame, target_series


def split_train_test(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible stratified train/test split."""

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def build_numeric_preprocessor(feature_columns: Sequence[str]) -> ColumnTransformer:
    """Create a simple numeric preprocessing block using standard scaling."""

    return ColumnTransformer(
        transformers=[("numeric", StandardScaler(), list(feature_columns))],
        remainder="drop",
    )
