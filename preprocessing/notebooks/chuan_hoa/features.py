"""Tạo target popularity_v1 và feature từ dữ liệu đã làm sạch (không leakage).

Bước làm sạch (clean_data.py) gọi build_features một lần, lưu bảng feature và manifest.
Bước huấn luyện chỉ đọc hai file này, KHÔNG tạo lại feature, nên hai bước luôn khớp nhau.
"""
import ast
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .config import (BIN_COLS, BINARY_COLS, CAT_COLS, DERIVED_NUM_COLS, FORBIDDEN_FEATURES,
                    LANG_COL, POLY_COLS, RAW_COUNT_COLS, TOPIC_COL)

DESC_TEXT_COL = "description_text"
LANG_TEXT_COL = "languages_text"


@dataclass
class FeatureSpec:
    """Schema feature đã kiểm tra: chỉ chứa cột CÓ DỮ LIỆU trong dataset hiện tại."""
    count_cols: List[str] = field(default_factory=list)   # log1p trong pipeline
    num_cols: List[str] = field(default_factory=list)
    bin_cols: List[str] = field(default_factory=list)     # chuyển thành bin (Bai02)
    poly_cols: List[str] = field(default_factory=list)    # đa thức (Bai06)
    bool_cols: List[str] = field(default_factory=list)
    cat_cols: List[str] = field(default_factory=list)
    lang_col: str = ""
    topic_col: str = ""           # TOPIC: chuỗi token, TF-IDF
    lang_text_col: str = ""       # LANGUAGES dạng chuỗi, TF-IDF (tùy chọn)
    desc_col: str = ""            # DESCRIPTION, TF-IDF (tùy chọn, thí nghiệm E4)

    def numeric_cols(self):
        return self.count_cols + self.num_cols

    def all_columns(self):
        cols = self.numeric_cols() + self.bin_cols + self.bool_cols + self.cat_cols
        cols += [c for c in (self.lang_col, self.topic_col, self.lang_text_col, self.desc_col) if c]
        return list(dict.fromkeys(cols))


def parse_list(value):
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            out = parser(text)
            return list(out) if isinstance(out, (list, tuple)) else [out]
        except (ValueError, SyntaxError, TypeError):
            continue
    return [t.strip() for t in text.split(",") if t.strip()]


def make_target(df):
    """popularity = (rank_pct(star_count) + rank_pct(forks_count)) / 2 trên cùng snapshot."""
    star = df["star_count"].rank(pct=True, method="average")
    fork = df["forks_count"].rank(pct=True, method="average")
    return ((star + fork) / 2).rename("popularity")


def build_features(df, snapshot):
    """Feature thô (chưa scale/encode). snapshot: thời điểm tham chiếu cố định cho cả dataset."""
    out = pd.DataFrame(index=df.index)

    def days(a, b):
        return ((a - b).dt.total_seconds() / 86400).clip(lower=0)

    out["repo_age_days"] = days(snapshot, df["created_at"])
    out["days_since_last_push"] = days(snapshot, df["pushed_at"])
    out["days_since_last_commit"] = days(snapshot, df["last_commit_date"])
    out["commit_rate_90d"] = df["commits_last_90_days"] / 90.0
    out["issue_close_ratio"] = df["closed_issues_count"] / df["total_issues_count"].replace(0, np.nan)
    out["pr_merge_ratio"] = df["merged_pull_requests_count"] / df["closed_pull_requests_count"].replace(0, np.nan)
    langs = df["languages"].map(parse_list)
    topics = df["topics"].map(parse_list)
    out["description_length"] = df["description"].fillna("").astype(str).str.len()
    out[DESC_TEXT_COL] = df["description"].fillna("").astype(str)
    out[LANG_TEXT_COL] = langs.map(lambda xs: " ".join(str(x).replace(" ", "-") for x in xs))
    out["num_languages"] = langs.map(len)
    out["num_topics"] = topics.map(len)
    out["readme_present"] = df["read_me_present"]
    out["has_issues"] = df["has_issues_flag"]
    out["has_wiki"] = df["has_wiki_flag"]
    out["primary_language"] = df["primary_language"].fillna("Unknown").astype(str)
    out["license_key"] = df["license_key"].fillna("none").astype(str)
    out[LANG_COL] = langs
    out[TOPIC_COL] = topics.map(lambda xs: " ".join(str(x).strip().replace(" ", "-") for x in xs))
    for c in RAW_COUNT_COLS:
        out[c] = df[c]
    leaked = FORBIDDEN_FEATURES & set(out.columns)
    assert not leaked, f"Feature bị leakage/định danh: {leaked}"
    return out


def _has_text(features, col):
    return col in features.columns and features[col].fillna("").astype(str).str.len().sum() > 0


def make_spec(features, log):
    """Lọc nhóm cột theo config, chỉ giữ cột có ít nhất một giá trị. Ghi lại cột bị bỏ."""
    def keep(cols):
        kept = []
        for c in cols:
            if c not in features.columns:
                log.append({"column": c, "action": "dropped", "reason": "không có trong dữ liệu"})
            elif features[c].notna().sum() == 0:
                log.append({"column": c, "action": "dropped", "reason": "toàn bộ giá trị thiếu"})
            else:
                kept.append(c)
        return kept

    spec = FeatureSpec(
        count_cols=keep(RAW_COUNT_COLS),
        num_cols=keep(DERIVED_NUM_COLS),
        bin_cols=keep(BIN_COLS),
        poly_cols=keep(POLY_COLS),
        bool_cols=keep(BINARY_COLS),
        cat_cols=keep(CAT_COLS),
        lang_col=LANG_COL if LANG_COL in features.columns else "",
        topic_col=TOPIC_COL if TOPIC_COL in features.columns else "",
        lang_text_col=LANG_TEXT_COL if _has_text(features, LANG_TEXT_COL) else "",
        desc_col=DESC_TEXT_COL if _has_text(features, DESC_TEXT_COL) else "",
    )
    if spec.lang_col and features[spec.lang_col].map(len).sum() == 0:
        spec.lang_col = ""
    return spec
