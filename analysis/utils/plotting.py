"""Tiện ích vẽ dùng chung. Dùng backend Agg để chạy headless và trong Streamlit."""
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def safe_log1p(s) -> pd.Series:
    """log1p cho số không âm; giá trị âm thành NaN (không kẹp âm thầm)."""
    s = pd.to_numeric(pd.Series(s), errors="coerce")
    return np.log1p(s.where(s >= 0))


def top_levels(series: pd.Series, n: int, min_n: int, exclude=()) -> list:
    """Các nhóm có cỡ mẫu >= min_n, lấy n nhóm lớn nhất, loại trừ nhãn cho trước."""
    counts = series.value_counts()
    counts = counts[~counts.index.isin(list(exclude))]
    counts = counts[counts >= min_n]
    return list(counts.index[:n])


def annotate_n(ax, n: int, loc=(0.98, 0.95)) -> None:
    ax.text(loc[0], loc[1], f"n = {n:,}", transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))


def sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)
