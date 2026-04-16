from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_selection import SelectPercentile, f_classif, f_regression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils.preprocess import build_preprocessor


def _build_estimator(task_type: str):
    if task_type == "classification":
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_depth=8,
            max_iter=300,
            l2_regularization=0.05,
            early_stopping=True,
            random_state=42,
        )
    return HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_depth=8,
        max_iter=300,
        l2_regularization=0.05,
        early_stopping=True,
        random_state=42,
    )


def _evaluate(y_true, y_pred, task_type: str) -> Dict[str, float]:
    if task_type == "classification":
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_v4(x, y, task_type: str) -> Tuple[Pipeline, Dict[str, float]]:
    """V4: advanced HGB model with percentile feature filtering."""
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    estimator = _build_estimator(task_type)

    selector = (
        SelectPercentile(score_func=f_classif, percentile=75)
        if task_type == "classification"
        else SelectPercentile(score_func=f_regression, percentile=75)
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(x)),
            ("feature_select", selector),
            ("model", estimator),
        ]
    )
    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_test)
    metrics = _evaluate(y_test, preds, task_type)
    return pipeline, metrics
