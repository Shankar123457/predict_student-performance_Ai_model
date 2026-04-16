from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Tuple

from models.v1_baseline import train_v1
from models.v2_improved import train_v2
from models.v3_feature_engineering import train_v3
from models.v4_advanced_model import train_v4
from models.v5_optimized import train_v5
from utils.preprocess import load_dataset, split_features_target


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.csv"
ARTIFACT_DIR = ROOT / "artifacts"
TARGET = "G3"
TASK_TYPE = "regression"


def _train_one(version: str, x, y) -> Tuple[object, Dict[str, float], Dict[str, object]]:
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


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset(str(DATA_PATH))
    x, y = split_features_target(df, TARGET)

    report: Dict[str, Dict[str, object]] = {}
    for version in ("v1", "v2", "v3", "v4", "v5"):
        model, metrics, params = _train_one(version, x, y)
        model_path = ARTIFACT_DIR / f"{version}_model.pkl"
        with model_path.open("wb") as handle:
            pickle.dump(model, handle)
        report[version] = {
            "model_path": str(model_path),
            "task_type": TASK_TYPE,
            "metrics": metrics,
            "best_params": params,
        }
        print(f"Trained {version.upper()} -> saved to {model_path}")

    report_path = ARTIFACT_DIR / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()
