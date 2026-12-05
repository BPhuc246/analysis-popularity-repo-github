"""Ghép dữ liệu, tạo X/y, chia Train/Test và tính ngưỡng phân nhóm."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import config as C
from .features import build_features
from .target import build_popularity_score


def _norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str)


def assemble_dataset(raw: pd.DataFrame, proc: pd.DataFrame):
    """Trả về (X, y, groups, repo_id).

    - Feature: lấy từ chính phiên bản đang xét (minmax / scale / zscore), sau khi bỏ cột star/fork/bin.
    - Target: tính từ star/fork gốc của dataset raw, join theo repo_id.
    """
    proc = proc.copy()
    proc[C.ID_COL] = _norm_id(proc[C.ID_COL])
    drop = [c for c in proc.columns if c in C.TARGET_SOURCE_COLS or C.is_binned_column(c)]
    proc = proc.drop(columns=drop)

    target = build_popularity_score(raw.assign(**{C.ID_COL: _norm_id(raw[C.ID_COL])}))
    target[C.ID_COL] = _norm_id(target[C.ID_COL])

    df = proc.merge(target, on=C.ID_COL, how="inner", validate="one_to_one")
    df = df.dropna(subset=[C.TARGET_COL]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Không có repo_id khớp giữa dataset đã xử lý và raw.")

    X = build_features(df)
    y = df[C.TARGET_COL].astype(float)
    groups = df["owner"].fillna("unknown").astype(str) if "owner" in df.columns else pd.Series("unknown", index=df.index)
    return X, y, groups, df[C.ID_COL]


def split_dataset(groups: pd.Series):
    """Chia 80/20 bằng random_state cố định. Có thể chia theo owner để kiểm tra tổng quát hóa."""
    idx = np.arange(len(groups))
    if C.USE_GROUP_SPLIT:
        splitter = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
        tr, te = next(splitter.split(idx, groups=groups))
    else:
        tr, te = train_test_split(idx, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
    return tr, te


def level_thresholds(y_train: pd.Series) -> list[float]:
    """Ngưỡng thấp/trung bình/cao lấy từ tập Train (tertile) theo yêu cầu mục 6.3."""
    q1, q2 = np.quantile(np.asarray(y_train, dtype=float), [1 / 3, 2 / 3])
    return [float(q1), float(q2)]
