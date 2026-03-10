"""Champion model utilities for retail credit PD estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_champion_model(preprocessor: ColumnTransformer) -> Pipeline:
    """Build the champion model pipeline.

    A regularized logistic regression is a common conservative baseline in
    retail credit scorecard settings.
    """

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=2_000, solver="lbfgs")),
        ]
    )


def fit_champion_model(
    features: pd.DataFrame, target: pd.Series, preprocessor: ColumnTransformer
) -> Pipeline:
    """Train the champion model pipeline."""

    model = build_champion_model(preprocessor)
    model.fit(features, target)
    return model


def predict_pd(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Predict point-in-time default probabilities."""

    return model.predict_proba(features)[:, 1]
