"""Đóng gói và tải model: pipeline (joblib) + cấu hình JSON + requirements.txt (mục 6.1)."""
from __future__ import annotations

import datetime as dt
import importlib.metadata as md
import json
import platform
from pathlib import Path

import joblib

from . import config as C

MODEL_FILE = "github_popularity_model.joblib"
CONFIG_FILE = "model_config.json"
PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "matplotlib", "streamlit"]


def _pkg_version(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
    except ImportError:
        pass
    return str(o)


def save_bundle(estimator, *, model_name: str, dataset_version: str, features: list[str],
                thresholds: list[float], best_params: dict, test_metrics: dict,
                top_features: list[dict], out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or C.SAVED_MODEL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, out_dir / MODEL_FILE)

    versions = {p: _pkg_version(p) for p in PACKAGES}
    cfg = {
        "model_name": model_name,
        "dataset_version": dataset_version,
        "features": features,
        "thresholds": thresholds,
        "best_params": best_params,
        "test_metrics": test_metrics,
        "top_features": top_features,
        "target": {
            "name": C.TARGET_COL,
            "definition": "(StarPercentile + ForkPercentile) / 2, tính trên dataset raw",
            "excluded_from_features": C.TARGET_SOURCE_COLS + C.ID_COLS,
        },
        "python_version": platform.python_version(),
        "library_versions": versions,
        "random_state": C.RANDOM_STATE,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / CONFIG_FILE).write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    req = "\n".join(f"{p}=={v}" for p, v in versions.items() if v) + "\n"
    (out_dir / "requirements.txt").write_text(req, encoding="utf-8")
    return out_dir


def load_bundle(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or C.SAVED_MODEL_DIR)
    model = joblib.load(out_dir / MODEL_FILE)
    cfg = json.loads((out_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    return {"model": model, **cfg}
