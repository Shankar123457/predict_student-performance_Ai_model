
from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import Dict

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from train_models import main as train_all_models
from utils.preprocess import load_dataset, split_features_target


ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
ARTIFACT_DIR = ROOT / "artifacts"

MODEL_PATHS = {
    "v1": ARTIFACT_DIR / "v1_model.pkl",
    "v2": ARTIFACT_DIR / "v2_model.pkl",
    "v3": ARTIFACT_DIR / "v3_model.pkl",
    "v4": ARTIFACT_DIR / "v4_model.pkl",
    "v5": ARTIFACT_DIR / "v5_model.pkl",
}
MODEL_CODE_FILES = {
    "v1": ROOT / "models" / "v1_baseline.py",
    "v2": ROOT / "models" / "v2_improved.py",
    "v3": ROOT / "models" / "v3_feature_engineering.py",
    "v4": ROOT / "models" / "v4_advanced_model.py",
    "v5": ROOT / "models" / "v5_optimized.py",
}

REQUIRED_FEATURES = ["age", "studytime", "failures", "absences", "G1", "G2"]

app = Flask(__name__, static_folder=str(DOCS_DIR), static_url_path="")
models_cache: Dict[str, object] = {}
feature_defaults: Dict[str, float] = {}




def _build_feature_defaults() -> Dict[str, float]:
    df = load_dataset(str(ROOT / "data" / "dataset.csv"))
    x, _ = split_features_target(df, "G3")
    defaults: Dict[str, float] = {}
    for column in x.columns:
        series = x[column]
        if pd.api.types.is_numeric_dtype(series):
            defaults[column] = float(series.median())
        else:
            defaults[column] = str(series.mode(dropna=True).iloc[0])
    return defaults

def _ensure_models() -> None:
    if not all(path.exists() for path in MODEL_PATHS.values()):
        raise RuntimeError("Model files missing. Train locally before deploy.")

def _load_model(version: str):
    if version in models_cache:
        return models_cache[version]
    model_path = MODEL_PATHS[version]
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    models_cache[version] = model
    return model


feature_defaults = _build_feature_defaults()


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    version = str(payload.get("model", "v5")).lower()
    if version not in MODEL_PATHS:
        return jsonify({"error": "Invalid model version. Use v1-v5."}), 400

    missing = [name for name in REQUIRED_FEATURES if name not in payload]
    if missing:
        return jsonify({"error": f"Missing input fields: {', '.join(missing)}"}), 400

    _ensure_models()
    model = _load_model(version)
    features = feature_defaults.copy()
    features.update(
        {
            "age": float(payload["age"]),
            "studytime": float(payload["studytime"]),
            "failures": float(payload["failures"]),
            "absences": float(payload["absences"]),
            "G1": float(payload["G1"]),
            "G2": float(payload["G2"]),
        }
    )
    frame = pd.DataFrame([features])
    prediction = float(model.predict(frame)[0])
    prediction = max(0.0, min(20.0, prediction))

    return jsonify(
        {
            "predicted_g3": round(prediction, 2),
            "model": version,
            "source": "trained_model",
        }
    )




@app.get("/api/model-code/<version>")
def model_code(version: str):
    version = version.lower()
    path = MODEL_CODE_FILES.get(version)
    if path is None or not path.exists():
        return jsonify({"error": "Invalid model version. Use v1-v5."}), 404
    return jsonify({"version": version, "code": path.read_text(encoding="utf-8")})


@app.get("/api/dataset")
def dataset():
    df = load_dataset(str(ROOT / "data" / "dataset.csv"))
    numeric_df = df.select_dtypes(include="number")
    max_rows = min(120, len(df))
    sampled = numeric_df.iloc[:max_rows].copy()
    labels = [f"R{i + 1}" for i in range(max_rows)]
    columns = sampled.columns.tolist()
    values = {col: sampled[col].astype(float).tolist() for col in columns}

    normalized_values = {}
    for col in columns:
        series = sampled[col]
        col_min = float(series.min())
        col_max = float(series.max())
        if col_max == col_min:
            normalized_values[col] = [0.5 for _ in range(len(series))]
        else:
            normalized_values[col] = [
                float((value - col_min) / (col_max - col_min))
                for value in series
            ]

    return jsonify(
        {
            "row_count_total": int(len(df)),
            "row_count_plotted": int(max_rows),
            "labels": labels,
            "columns": columns,
            "values": values,
            "normalized_values": normalized_values,
        }
    )


@app.get("/")
def home():
    return send_from_directory(str(DOCS_DIR), "index.html")


@app.get("/<path:file_path>")
def static_files(file_path: str):
    return send_from_directory(str(DOCS_DIR), file_path)


if __name__ == "__main__":
   
    _ensure_models()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)