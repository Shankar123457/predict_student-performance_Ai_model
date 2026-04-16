from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_dataset(data_path: str) -> pd.DataFrame:
    """Load CSV with delimiter auto detection."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            sep = dialect.delimiter
        except csv.Error:
            sep = ","
    return pd.read_csv(path, sep=sep)


def infer_task_type(y: pd.Series) -> str:
    """
    Infer whether target is regression or classification.
    Uses unique-count heuristic for numeric labels.
    """
    if y.dtype == "object" or str(y.dtype).startswith("category"):
        return "classification"
    unique_vals = y.nunique(dropna=True)
    if unique_vals <= 20:
        return "classification"
    return "regression"


def split_features_target(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Return X and y with a target existence check."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset.")
    x = df.drop(columns=[target])
    y = df[target]
    return x, y


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    """Create robust preprocessing for numeric + categorical columns."""
    numeric_features = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = x.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
