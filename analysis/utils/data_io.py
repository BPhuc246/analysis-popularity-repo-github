"""Đọc/ghi dữ liệu, bảng và hình. Mọi đường dẫn lấy từ config."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

import config as cfg

TIME_COLS = cfg.TIME_COLS


def read_raw() -> pd.DataFrame:
    if not cfg.RAW_FILE.exists():
        raise FileNotFoundError(f"Chưa có dữ liệu raw: {cfg.RAW_FILE}. Đặt file vào analysis/data/raw/.")
    df = pd.read_csv(cfg.RAW_FILE, low_memory=False)
    df[cfg.ID_COL] = df[cfg.ID_COL].astype(str)
    return df


def read_processed(version: str) -> pd.DataFrame:
    if version not in cfg.PROCESSED_FILES:
        raise KeyError(f"Phiên bản không hợp lệ: {version}")
    path = cfg.PROCESSED_FILES[version]
    if not path.exists():
        raise FileNotFoundError(f"Chưa có file chuẩn hóa: {path}")
    df = pd.read_csv(path, low_memory=False)
    raw = read_raw()
    base = pd.read_csv(cfg.PROCESSED_FILES['raw'])
    assert raw[cfg.ID_COL].is_unique and len(base) == len(raw) == len(df)
    for c in set(base) & set(raw):
        np.testing.assert_allclose(base[c], raw[c], equal_nan=True)
    if version != 'raw':
        log = np.log1p(base[df.columns].fillna(base[df.columns].median()))
        expected = log if version == 'log1p' else {'minmax': MinMaxScaler, 'zscore': StandardScaler, 'robust': RobustScaler}[version]().fit_transform(log)
        np.testing.assert_allclose(df, expected, atol=1e-8)
    df.insert(0, cfg.ID_COL, raw[cfg.ID_COL].values)
    return df


def read_analysis() -> pd.DataFrame:
    if not cfg.ANALYSIS_DATASET.exists():
        raise FileNotFoundError("Chưa có analysis_dataset.csv. Chạy 02_data_quality.py trước.")
    df = pd.read_csv(cfg.ANALYSIS_DATASET, low_memory=False)
    for c in TIME_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    df[cfg.ID_COL] = df[cfg.ID_COL].astype(str)
    return df


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = cfg.TABLE_DIR / name
    df.to_csv(path, index=index, encoding="utf-8")
    return path


def save_figure(fig, name: str) -> Path:
    path = cfg.FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def save_text(text: str, name: str) -> Path:
    path = cfg.REPORT_DIR / name
    path.write_text(text, encoding="utf-8")
    return path
