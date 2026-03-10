"""Challenger model utilities for retail credit PD estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def build_challenger_model(preprocessor: ColumnTransformer) -> Pipeline:
    """Build the challenger model pipeline.

    The model is intentionally constrained to keep behavior interpretable and
    avoid overfitting in small portfolio-style exercises.
    """

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=4,
                    min_samples_leaf=40,
                    random_state=42,
                ),
            ),
        ]
    )


def fit_challenger_model(
    features: pd.DataFrame, target: pd.Series, preprocessor: ColumnTransformer
) -> Pipeline:
    """Train the challenger model pipeline."""

    model = build_challenger_model(preprocessor)
    model.fit(features, target)
    return model


def predict_pd(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Predict point-in-time default probabilities."""

    return model.predict_proba(features)[:, 1]
