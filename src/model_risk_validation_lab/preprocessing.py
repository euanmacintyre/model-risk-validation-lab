"""Preprocessing helpers for PD model training and evaluation."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "default_flag"
UCI_CATEGORICAL_COLUMNS = [
    "sex",
    "education",
    "marriage",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
]


def split_features_target(
    data: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Split model inputs and target from a prepared dataset."""

    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in data.")

    feature_frame = data.drop(columns=[target_column]).copy()
    target_series = data[target_column].astype(int).copy()
    return feature_frame, target_series


def get_numeric_and_categorical_columns(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature columns.

    Rules:
    - always remove target column from feature candidates
    - for the UCI credit dataset, use explicit interview-friendly column groups
    - for other datasets, infer categorical columns from object/category/bool dtypes
    """

    feature_columns = [column for column in data.columns if column != target_column]
    if not feature_columns:
        raise ValueError("No feature columns found after excluding target.")

    # Explicit UCI treatment keeps variable typing transparent for interviews.
    has_uci_signature = all(column in feature_columns for column in UCI_CATEGORICAL_COLUMNS)
    if has_uci_signature:
        categorical_columns = [column for column in UCI_CATEGORICAL_COLUMNS if column in feature_columns]
        numeric_columns = [column for column in feature_columns if column not in categorical_columns]
        return numeric_columns, categorical_columns

    categorical_columns = [
        column
        for column in feature_columns
        if (
            pd.api.types.is_object_dtype(data[column])
            or isinstance(data[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(data[column])
        )
    ]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    return numeric_columns, categorical_columns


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


def build_preprocessor(
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str] | None = None,
) -> ColumnTransformer:
    """Build a simple interview-friendly preprocessing pipeline."""

    categorical_columns = list(categorical_columns or [])
    numeric_columns = list(numeric_columns)
    if not numeric_columns and not categorical_columns:
        raise ValueError("At least one numeric or categorical feature is required.")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_numeric_preprocessor(feature_columns: Sequence[str]) -> ColumnTransformer:
    """Build a numeric-only preprocessor for synthetic workflows."""

    return build_preprocessor(numeric_columns=feature_columns, categorical_columns=[])


def build_preprocessor_from_data(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> ColumnTransformer:
    """Create a preprocessor directly from a dataframe."""

    numeric_columns, categorical_columns = get_numeric_and_categorical_columns(
        data=data,
        target_column=target_column,
    )
    return build_preprocessor(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
