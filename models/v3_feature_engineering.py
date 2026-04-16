from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from utils.preprocess import build_preprocessor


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


def _build_search(task_type: str) -> GridSearchCV:
    selector_model = (
        RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)
        if task_type == "classification"
        else RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
    )
    main_model = (
        RandomForestClassifier(random_state=42, n_jobs=-1)
        if task_type == "classification"
        else RandomForestRegressor(random_state=42, n_jobs=-1)
    )

    pipeline = Pipeline(
        steps=[
            ("poly", PolynomialFeatures(include_bias=False)),
            ("select", SelectFromModel(selector_model, threshold="median")),
            ("model", main_model),
        ]
    )

    param_grid = {
        "poly__degree": [1, 2],
        "model__n_estimators": [200, 350],
        "model__max_depth": [None, 10, 16],
        "model__min_samples_leaf": [1, 2, 4],
    }
    scoring = "f1_weighted" if task_type == "classification" else "neg_root_mean_squared_error"
    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring=scoring,
        n_jobs=-1,
        verbose=0,
    )


def train_v3(x, y, task_type: str) -> Tuple[Pipeline, Dict[str, float], Dict[str, object]]:
    """
    V3: feature engineering + feature selection + GridSearchCV.
    Improves V2 by adding interaction terms and CV-based hyperparameter tuning.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    preprocess = build_preprocessor(x)
    x_train_transformed = preprocess.fit_transform(x_train, y_train)
    x_test_transformed = preprocess.transform(x_test)

    search = _build_search(task_type)
    search.fit(x_train_transformed, y_train)

    best_model = search.best_estimator_
    preds = best_model.predict(x_test_transformed)
    metrics = _evaluate(y_test, preds, task_type)

    full_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("engineered_model", best_model),
        ]
    )
    return full_pipeline, metrics, search.best_params_
