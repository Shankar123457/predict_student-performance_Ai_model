from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import randint, uniform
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
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from utils.preprocess import build_preprocessor


def _evaluate(y_true, y_pred, task_type: str) -> Dict[str, float]:
    if task_type == "classification":
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _build_pipeline(x, task_type: str) -> Pipeline:
    preprocessor = build_preprocessor(x)
    selector = (
        SelectPercentile(score_func=f_classif, percentile=70)
        if task_type == "classification"
        else SelectPercentile(score_func=f_regression, percentile=70)
    )
    estimator = (
        HistGradientBoostingClassifier(random_state=42)
        if task_type == "classification"
        else HistGradientBoostingRegressor(random_state=42)
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("feature_select", selector),
            ("model", estimator),
        ]
    )


def train_v5(x, y, task_type: str) -> Tuple[Pipeline, Dict[str, float], Dict[str, object]]:
    """
    V5: optimized final model.
    Solves remaining V4 gaps with:
    - broader RandomizedSearchCV hyperparameter search
    - stronger CV strategy (RepeatedKFold / StratifiedKFold)
    - feature percentile tuning as part of search
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    pipeline = _build_pipeline(x, task_type)

    cv = (
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if task_type == "classification"
        else RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    )
    scoring = "f1_weighted" if task_type == "classification" else "neg_root_mean_squared_error"

    param_distributions = {
        "feature_select__percentile": randint(50, 96),
        "model__learning_rate": uniform(0.02, 0.18),
        "model__max_iter": randint(200, 800),
        "model__max_leaf_nodes": randint(15, 80),
        "model__min_samples_leaf": randint(10, 60),
        "model__l2_regularization": uniform(0.0, 0.4),
        "model__max_depth": [None, 4, 6, 8, 10, 12],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=45,
        scoring=scoring,
        n_jobs=-1,
        cv=cv,
        random_state=42,
        verbose=0,
    )
    search.fit(x_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(x_test)
    metrics = _evaluate(y_test, predictions, task_type)

    return best_model, metrics, search.best_params_
