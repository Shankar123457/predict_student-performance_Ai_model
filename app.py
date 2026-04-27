from __future__ import annotations

import json
import logging
import os
import pickle
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

from train_models import main as train_all_models
from utils.preprocess import load_dataset, split_features_target

# ---------------------------------------------------------------------------
ROOT         = Path(__file__).resolve().parent
DOCS_DIR     = ROOT / "docs"
ARTIFACT_DIR = ROOT / "artifacts"

MODEL_PATHS = {v: ARTIFACT_DIR / f"{v}_model.pkl" for v in ("v1","v2","v3","v4","v5")}
MODEL_CODE_FILES = {
    "v1": ROOT / "models" / "v1_baseline.py",
    "v2": ROOT / "models" / "v2_improved.py",
    "v3": ROOT / "models" / "v3_feature_engineering.py",
    "v4": ROOT / "models" / "v4_advanced_model.py",
    "v5": ROOT / "models" / "v5_optimized.py",
}
REQUIRED_FEATURES = ["age", "studytime", "failures", "absences", "G1", "G2"]
VALID_VERSIONS    = {"v1","v2","v3","v4","v5"}

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("app")

app          = Flask(__name__, static_folder=str(DOCS_DIR), static_url_path="")
models_cache: Dict[str, object] = {}
feature_defaults: Dict[str, Any] = {}
_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class _FieldError(Exception):
    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field    = field
        self.message  = message

def _validate(payload: Dict) -> Dict:
    def req_int(name, lo, hi):
        v = payload.get(name)
        if v is None: raise _FieldError(name, f"field {name} is required")
        try: v = int(v)
        except: raise _FieldError(name, f"field {name} must be an integer")
        if not lo <= v <= hi: raise _FieldError(name, f"field {name} is out of range ({lo}–{hi})")
        return v

    def req_float(name, lo, hi):
        v = payload.get(name)
        if v is None: raise _FieldError(name, f"field {name} is required")
        try: v = float(v)
        except: raise _FieldError(name, f"field {name} must be a number")
        if not lo <= v <= hi: raise _FieldError(name, f"field {name} is out of range ({lo}–{hi})")
        return v

    model = str(payload.get("model","v5")).lower()
    if model not in VALID_VERSIONS:
        raise _FieldError("model", f"model must be one of {sorted(VALID_VERSIONS)}")

    return {
        "age":       req_int("age",       10, 30),
        "studytime": req_int("studytime",  1,  4),
        "failures":  req_int("failures",   0, 10),
        "absences":  req_int("absences",   0,100),
        "G1":        req_float("G1",       0, 20),
        "G2":        req_float("G2",       0, 20),
        "model":     model,
    }

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_defaults() -> Dict:
    df    = load_dataset(str(ROOT / "data" / "dataset.csv"))
    x, _ = split_features_target(df, "G3")
    out   = {}
    for col in x.columns:
        s = x[col]
        out[col] = float(s.median()) if pd.api.types.is_numeric_dtype(s) else str(s.mode(dropna=True).iloc[0])
    return out

def _ensure_models():
    if not all(p.exists() for p in MODEL_PATHS.values()):
        raise RuntimeError("Model files missing — run: python train.py")

def _load_model(version: str):
    if version in models_cache: return models_cache[version]
    with MODEL_PATHS[version].open("rb") as f: m = pickle.load(f)
    models_cache[version] = m
    return m

def _build_frame(vals: Dict) -> pd.DataFrame:
    features = feature_defaults.copy()
    features.update({k: float(v) for k, v in vals.items() if k != "model"})
    return pd.DataFrame([features])

def _v5_interval(model, vals: Dict) -> Dict:
    rng  = np.random.default_rng(42)
    preds = []
    for _ in range(80):
        noisy = feature_defaults.copy()
        for k in ("age","studytime","failures","absences","G1","G2"):
            v    = float(vals[k])
            noisy[k] = v + rng.normal(0, abs(v)*0.05 if v != 0 else 0.1)
        p = float(_load_model("v5").predict(pd.DataFrame([noisy]))[0])
        preds.append(max(0.0, min(20.0, p)))
    lo = max(0.0, float(np.percentile(preds, 5)))
    hi = min(20.0, float(np.percentile(preds, 95)))
    return {"lower": round(lo,2), "upper": round(hi,2), "confidence": 0.90}

def _cors(r: Response) -> Response:
    r.headers["Access-Control-Allow-Origin"] = "*"
    return r

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
@app.before_request
def _before(): request._t0 = time.perf_counter()

@app.after_request
def _after(r: Response) -> Response:
    ms = round((time.perf_counter() - request._t0)*1000, 1)
    log.info("%s %s → %d  (%.1f ms)", request.method, request.path, r.status_code, ms)
    return r

# ---------------------------------------------------------------------------
feature_defaults = _build_defaults()

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        vals = _validate(payload)
    except _FieldError as e:
        return jsonify({"error": e.message, "field": e.field}), 422
    try:
        _ensure_models()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503

    model      = _load_model(vals["model"])
    frame      = _build_frame(vals)
    raw        = float(model.predict(frame)[0])
    prediction = max(0.0, min(20.0, raw))

    log.info("PREDICT model=%s inputs=%s → %.2f", vals["model"],
             {k: vals[k] for k in REQUIRED_FEATURES}, prediction)

    body: Dict[str, Any] = {
        "predicted_g3": round(prediction, 2),
        "model":        vals["model"],
        "source":       "trained_model",
    }
    if vals["model"] == "v5":
        body["interval"] = _v5_interval(model, vals)

    return _cors(jsonify(body))


@app.get("/api/benchmark")
def benchmark():
    p = ARTIFACT_DIR / "benchmark.json"
    if not p.exists():
        return _cors(jsonify({"error":"Models not trained yet","hint":"Run python train.py first"})), 404
    return _cors(jsonify(json.loads(p.read_text(encoding="utf-8"))))


@app.post("/api/train")
def train_start():
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {"job_id": job_id, "status": "running", "progress": "0/5", "error": None}

    def _run():
        def _cb(ver, done, total):
            with _jobs_lock: _jobs[job_id]["progress"] = f"{ver} ({done}/{total})"
        try:
            models_cache.clear()
            train_all_models(progress_callback=_cb)
            with _jobs_lock:
                _jobs[job_id]["status"]   = "done"
                _jobs[job_id]["progress"] = "5/5"
        except Exception as exc:
            with _jobs_lock:
                _jobs[job_id]["status"] = "error"
                _jobs[job_id]["error"]  = str(exc)

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": job_id, "status": "started"}), 202


@app.get("/api/train/status")
def train_status():
    job = _jobs.get(request.args.get("job_id",""))
    if not job: return jsonify({"error":"Unknown job_id"}), 404
    return jsonify(job)


@app.get("/api/model-code/<version>")
def model_code(version: str):
    version = version.lower()
    path    = MODEL_CODE_FILES.get(version)
    if not path or not path.exists():
        return jsonify({"error":"Invalid model version"}), 404
    return jsonify({"version": version, "code": path.read_text(encoding="utf-8")})


@app.get("/api/dataset")
def dataset():
    df      = load_dataset(str(ROOT / "data" / "dataset.csv"))
    num_df  = df.select_dtypes(include="number")
    # Return ALL rows (no cap)
    labels  = [f"R{i+1}" for i in range(len(num_df))]
    cols    = num_df.columns.tolist()
    values  = {c: num_df[c].astype(float).tolist() for c in cols}
    norm    = {}
    for c in cols:
        mn, mx = float(num_df[c].min()), float(num_df[c].max())
        norm[c] = [0.5]*len(num_df) if mx==mn else [(v-mn)/(mx-mn) for v in num_df[c]]
    return _cors(jsonify({
        "row_count_total":   int(len(df)),
        "row_count_plotted": int(len(num_df)),
        "labels": labels, "columns": cols,
        "values": values, "normalized_values": norm,
    }))


@app.get("/api/dataset-stats")
def dataset_stats():
    """Return pre-computed analytics for the dataset showcase page."""
    df  = load_dataset(str(ROOT / "data" / "dataset.csv"))
    g3  = df["G3"].astype(float)

    # Correlation of each numeric feature with G3
    corr = {}
    for c in df.select_dtypes(include="number").columns:
        if c == "G3": continue
        x = df[c].astype(float)
        n = len(x); mx = x.mean(); mg = g3.mean()
        num = ((x - mx)*(g3 - mg)).sum()
        den = (((x-mx)**2).sum() * ((g3-mg)**2).sum())**0.5
        corr[c] = round(float(num/den) if den else 0.0, 3)

    # Study time groups
    st_avg = df.groupby("studytime")["G3"].mean().round(2).to_dict()
    # Failures groups
    fail_avg = df.groupby("failures")["G3"].mean().round(2).to_dict()
    # G1/G2/G3 averages
    grade_means = {
        "G1": round(float(df["G1"].mean()), 2),
        "G2": round(float(df["G2"].mean()), 2),
        "G3": round(float(g3.mean()), 2),
    }
    # G3 bins
    bins  = [(0,4),(5,9),(10,12),(13,15),(16,18),(19,20)]
    g3dist = {}
    for lo, hi in bins:
        g3dist[f"{lo}–{hi}"] = int(((g3 >= lo) & (g3 <= hi)).sum())

    return _cors(jsonify({
        "total_rows":    int(len(df)),
        "avg_g3":        round(float(g3.mean()),2),
        "median_g3":     round(float(g3.median()),2),
        "pass_rate":     round(float((g3 >= 10).mean()*100),1),
        "top_grade_pct": round(float((g3 >= 16).mean()*100),1),
        "correlation_with_g3": corr,
        "studytime_avg_g3":    {str(k): v for k,v in st_avg.items()},
        "failures_avg_g3":     {str(k): v for k,v in fail_avg.items()},
        "grade_progression":   grade_means,
        "g3_distribution":     g3dist,
    }))


@app.get("/")
def home(): return send_from_directory(str(DOCS_DIR), "index.html")

@app.get("/<path:file_path>")
def static_files(file_path: str): return send_from_directory(str(DOCS_DIR), file_path)

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _ensure_models()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))