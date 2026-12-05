"""Dự đoán cho repository mới (mục 6.2 kế hoạch).

Đầu vào là dict metadata giống các cột của dataset. star_count/forks_count không cần nhập
và sẽ bị bỏ qua vì chúng là thành phần tạo target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import build_features
from .packaging import load_bundle

LEVELS = ("thấp", "trung bình", "cao")
CHECK_FIELDS = [
    "primary_language", "languages", "description", "topics", "created_at", "pushed_at",
    "open_issues_count", "size_kb", "has_issues", "has_wiki", "license_key", "default_branch",
]


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def predict_repository(repo_data: dict, bundle: dict | None = None) -> dict:
    if not isinstance(repo_data, dict) or not repo_data:
        raise ValueError("repo_data phải là dict chứa metadata của repository.")
    bundle = bundle or load_bundle()

    warnings = [f"Thiếu '{k}': kết quả có thể kém tin cậy." for k in CHECK_FIELDS if _is_missing(repo_data.get(k))]
    if any(k in repo_data for k in C.TARGET_SOURCE_COLS):
        warnings.append("star_count/forks_count được bỏ qua vì là thành phần tạo target.")

    X = build_features(pd.DataFrame([repo_data]))[bundle["features"]]
    score = float(np.clip(bundle["model"].predict(X)[0], 0.0, 1.0))
    t_low, t_high = bundle["thresholds"]
    level = LEVELS[0] if score < t_low else LEVELS[1] if score < t_high else LEVELS[2]
    return {
        "popularity_score": round(score, 4),
        "level": level,
        "top_features": bundle["top_features"][:5],
        "warnings": warnings,
        "model": bundle["model_name"],
    }
