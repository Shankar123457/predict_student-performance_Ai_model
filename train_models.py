from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

from models.v1_baseline import train_v1
from models.v2_improved import train_v2
from models.v3_feature_engineering import train_v3
from models.v4_advanced_model import train_v4
from models.v5_optimized import train_v5
from utils.preprocess import load_dataset, split_features_target


# ---------------------------------------------------------------------------
# Logging setup — structured timestamps
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.csv"
ARTIFACT_DIR = ROOT / "artifacts"
TARGET = "G3"
TASK_TYPE = "regression"

VERSIONS = ("v1", "v2", "v3", "v4", "v5")


def _train_one(
    version: str, x, y
) -> Tuple[object, Dict[str, float], Dict[str, object]]:
    if version == "v1":
        model, metrics = train_v1(x, y, TASK_TYPE)
        return model, metrics, {}
    if version == "v2":
        model, metrics = train_v2(x, y, TASK_TYPE)
        return model, metrics, {}
    if version == "v3":
        model, metrics, params = train_v3(x, y, TASK_TYPE)
        return model, metrics, params
    if version == "v4":
        model, metrics = train_v4(x, y, TASK_TYPE)
        return model, metrics, {}
    if version == "v5":
        model, metrics, params = train_v5(x, y, TASK_TYPE)
        return model, metrics, params
    raise ValueError(f"Unsupported version: {version}")


def _print_summary_table(benchmark: List[Dict]) -> None:
    """Print a formatted comparison table to the console after training."""
    header = f"{'Version':<10} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'Time (s)':>10}"
    sep = "-" * len(header)
    log.info("Training summary:\n%s\n%s", header, sep)
    for row in benchmark:
        t = f"{row['train_time_sec']:.2f}" if row["train_time_sec"] is not None else "N/A"
        mae = f"{row['mae']:.4f}" if row["mae"] is not None else "N/A"
        rmse = f"{row['rmse']:.4f}" if row["rmse"] is not None else "N/A"
        r2 = f"{row['r2']:.4f}" if row["r2"] is not None else "N/A"
        log.info(
            "  %-8s %8s %8s %8s %10s",
            row["version"],
            mae,
            rmse,
            r2,
            t,
        )


def main(progress_callback=None) -> None:
    """
    Train all model versions, save .pkl artifacts, training_report.json,
    and benchmark.json.

    Args:
        progress_callback: optional callable(version_label, index, total)
            called after each version completes. Used by the async /api/train
            endpoint to update progress state.
    """
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading dataset from %s", DATA_PATH)
    df = load_dataset(str(DATA_PATH))
    x, y = split_features_target(df, TARGET)
    log.info("Dataset loaded: %d rows, %d features, target=%s", len(df), x.shape[1], TARGET)

    report: Dict[str, Dict[str, object]] = {}
    benchmark: List[Dict] = []

    for idx, version in enumerate(VERSIONS):
        log.info("Training %s ...", version.upper())
        t_start = time.perf_counter()

        try:
            model, metrics, params = _train_one(version, x, y)
        except Exception as exc:
            log.error("Training %s failed: %s", version.upper(), exc)
            raise

        elapsed = time.perf_counter() - t_start

        model_path = ARTIFACT_DIR / f"{version}_model.pkl"
        with model_path.open("wb") as handle:
            pickle.dump(model, handle)

        report[version] = {
            "model_path": str(model_path),
            "task_type": TASK_TYPE,
            "metrics": metrics,
            "best_params": params,
            "train_time_sec": round(elapsed, 3),
        }

        benchmark_entry = {
            "version": version.upper(),
            "mae": round(metrics.get("mae", 0.0), 4) if "mae" in metrics else None,
            "rmse": round(metrics.get("rmse", 0.0), 4) if "rmse" in metrics else None,
            "r2": round(metrics.get("r2", 0.0), 4) if "r2" in metrics else None,
            "train_time_sec": round(elapsed, 3),
        }
        benchmark.append(benchmark_entry)

        log.info(
            "%s done in %.2fs — MAE=%.4f  RMSE=%.4f  R²=%.4f",
            version.upper(),
            elapsed,
            benchmark_entry["mae"] or 0,
            benchmark_entry["rmse"] or 0,
            benchmark_entry["r2"] or 0,
        )

        if progress_callback is not None:
            progress_callback(version.upper(), idx + 1, len(VERSIONS))

    # Save full report
    report_path = ARTIFACT_DIR / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved training_report.json → %s", report_path)

    # Save lightweight benchmark
    benchmark_path = ARTIFACT_DIR / "benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    log.info("Saved benchmark.json → %s", benchmark_path)

    _print_summary_table(benchmark)
    log.info("All versions trained successfully.")


if __name__ == "__main__":
    main()
