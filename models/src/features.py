"""Tạo feature từ metadata repository.

Nguyên tắc chống leakage:
- Chỉ xuất các cột trong danh sách cho phép; star/fork/bin và định danh không bao giờ vào X.
- Mỗi dòng chỉ dùng thông tin của chính nó. Các bước fit (imputer, scaler, encoder, TF-IDF)
  nằm trong Pipeline và chỉ fit trên Train (hoặc fold train khi CV).
"""
from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd

from . import config as C


def _series(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index, dtype="object")


def _to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", utc=True)


def _to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _signed_log1p(x):
    """log có dấu: xác định cho cả giá trị âm (dataset z-score có số âm)."""
    return np.sign(x) * np.log1p(np.abs(x))


def _days(delta: pd.Series) -> pd.Series:
    return (delta.dt.total_seconds() / 86400).clip(lower=0)


def _to_binary(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    txt = s.astype(str).str.strip().str.lower()
    return txt.isin(["true", "1", "1.0", "yes"]).astype(int)


def parse_list(value) -> list:
    """Chuyển chuỗi list/dict/CSV thành list phần tử (topics, languages)."""
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.keys())
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if not isinstance(value, str) and pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    if text[0] in "[{":
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
            except (ValueError, SyntaxError, TypeError):
                continue
            return list(parsed.keys()) if isinstance(parsed, dict) else list(parsed)
    return [t.strip() for t in text.split(",") if t.strip()]


def _reference_time(now) -> pd.Timestamp:
    ts = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def build_features(df: pd.DataFrame, now=None) -> pd.DataFrame:
    """Tạo ma trận feature X từ metadata.

    Khi thiếu collected_at (ví dụ repo mới khi demo), dùng `now` làm mốc thời gian.
    Trong training, mốc là collected_at của từng dòng để tránh lệch thời gian.
    """
    ref = _reference_time(now)
    created = _to_datetime(_series(df, "created_at"))
    pushed = _to_datetime(_series(df, "pushed_at"))
    collected = _to_datetime(_series(df, "collected_at")).fillna(ref)

    out = pd.DataFrame(index=df.index)
    out["repo_age_days"] = _days(collected - created)
    out["days_since_push"] = _days(collected - pushed)
    if C.USE_UPDATED_AT:
        updated = _to_datetime(_series(df, "updated_at"))
        out["days_since_update"] = _days(collected - updated)

    desc = _series(df, "description").fillna("").astype(str)
    readme = _series(df, "read_me").fillna("").astype(str)
    out["log_description_length"] = _signed_log1p(desc.str.len())
    out["log_readme_length"] = _signed_log1p(readme.str.len())

    topics = _series(df, "topics").map(parse_list)
    languages = _series(df, "languages").map(parse_list)
    out["num_topics"] = topics.map(len)
    out["num_languages"] = languages.map(len)
    out[C.TEXT_FEATURE] = topics.map(lambda ts: " ".join(str(t).strip().replace(" ", "_") for t in ts))

    out["log_open_issues"] = _signed_log1p(_to_numeric(_series(df, "open_issues_count")).fillna(0))
    out["log_size_kb"] = _signed_log1p(_to_numeric(_series(df, "size_kb")).fillna(0))
    out["has_issues"] = _to_binary(_series(df, "has_issues"))
    out["has_wiki"] = _to_binary(_series(df, "has_wiki"))

    out["primary_language"] = _series(df, "primary_language").fillna("unknown").astype(str)
    out["license_key"] = _series(df, "license_key").fillna("none").astype(str)
    out["default_branch"] = _series(df, "default_branch").fillna("unknown").astype(str)

    X = out[C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES + [C.TEXT_FEATURE]]
    assert_no_leakage(X)
    return X


def assert_no_leakage(X: pd.DataFrame) -> None:
    forbidden = set(C.ID_COLS) | set(C.TARGET_SOURCE_COLS) | {C.TARGET_COL}
    bad = [c for c in X.columns if c in forbidden or C.is_binned_column(c)]
    if bad:
        raise ValueError(f"Phát hiện cột rò rỉ thông tin target trong X: {bad}")
