from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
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
from sklearn.preprocessing import OneHotEncoder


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


def train_v1(x, y, task_type: str) -> Tuple[Pipeline, Dict[str, float]]:
    """
    V1: intentionally weak baseline.
    - Drops rows with any missing values.
    - Uses one-hot encoding without robust imputation/scaling strategy.
    - Uses simple linear/logistic model with no tuning.
    """
    data = x.copy()
    data["__target__"] = y
    data = data.dropna()
    x_clean = data.drop(columns="__target__")
    y_clean = data["__target__"]

    x_train, x_test, y_train, y_test = train_test_split(
        x_clean, y_clean, test_size=0.2, random_state=42
    )

    estimator = (
        LogisticRegression(max_iter=1000, random_state=42)
        if task_type == "classification"
        else LinearRegression()
    )

    pipeline = Pipeline(
        steps=[
            ("encode", OneHotEncoder(handle_unknown="ignore")),
            ("model", estimator),
        ]
    )
    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_test)
    metrics = _evaluate(y_test, preds, task_type)
    return pipeline, metrics
