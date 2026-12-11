"""Giai đoạn 3 - Thống kê mô tả theo Bài 05 (Deliverable D2).

- Hướng trung tâm: mean, median, mode (raw). So sánh mean với median.
- Độ phân tán: range, Q1-Q3, IQR, variance, std (ddof=1), CV = std/mean (chỉ khi mean != 0).
- Hình dạng: skewness, excess kurtosis (bias=False, fisher=True); ghi rõ quy ước.
- Ngoại lệ: quy tắc IQR chỉ đánh dấu, không xóa.
- Biến phân loại: value_counts. Vị trí một repo so với toàn tập: percentile.
- So sánh ba bản chuẩn hóa riêng: mô tả từng bản (không gộp).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_analysis, read_processed, save_table  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.stats_tests import iqr_bounds  # noqa: E402

log = get_logger("03_descriptive_eda")

CENTRAL_VARS = ["star_count", "forks_count", "open_issues_count", "size_kb",
                "repo_age_days", "days_since_push"]
CAT_VARS = ["primary_language", "license_key", "default_branch", "has_issues", "has_wiki", "has_readme"]


def describe_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    rows = []
    for v in cols:
        s = pd.to_numeric(df[v], errors="coerce")
        x = s.dropna()
        if len(x) < 3:
            continue
        q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        mean = x.mean()
        std = x.std(ddof=1)
        lo, hi = iqr_bounds(x)
        mode_val = x.round(0).mode()
        rows.append({
            "variable": v, "n": int(len(x)), "missing": int(s.isna().sum()),
            "mean": mean, "median": med, "mode_rounded": mode_val.iloc[0] if len(mode_val) else np.nan,
            "mean_minus_median": mean - med,
            "min": x.min(), "q1": q1, "q3": q3, "max": x.max(),
            "range": x.max() - x.min(), "iqr": iqr,
            "variance_ddof1": x.var(ddof=1), "std_ddof1": std,
            "cv_pct": 100 * std / mean if mean != 0 else np.nan,
            "skewness": skew(x, bias=False), "excess_kurtosis_fisher": kurtosis(x, fisher=True, bias=False),
            "lower_fence_iqr": lo, "upper_fence_iqr": hi,
            "outlier_n_iqr": int(((x < lo) | (x > hi)).sum()),
            "outlier_pct_iqr": round(100 * float(((x < lo) | (x > hi)).mean()), 3),
        })
    return pd.DataFrame(rows)


def categorical_counts(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for v in CAT_VARS:
        vc = df[v].astype(str).value_counts(dropna=False)
        for lab, n in vc.items():
            out.append({"variable": v, "level": lab, "count": int(n), "pct": round(100 * n / len(df), 3)})
    return pd.DataFrame(out)


def percentile_table(df: pd.DataFrame) -> pd.DataFrame:
    s = df["star_count"].dropna()
    rows = []
    for p in [10, 25, 50, 75, 90, 95, 99]:
        rows.append({"percentile": p, "star_count_value": float(np.percentile(s, p))})
    return pd.DataFrame(rows)


def normalized_versions(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Mô tả từng bản chuẩn hóa riêng, đối chiếu với raw theo repo_id. Không gộp dataset."""
    rows = []
    for version in cfg.PROCESSED_FILES:
        try:
            proc = read_processed(version)
        except FileNotFoundError:
            continue
        for col in [c for c in proc.columns if c != cfg.ID_COL]:
            x = pd.to_numeric(proc[col], errors="coerce").dropna()
            rows.append({"version": version, "column": col, "n": len(x),
                         "mean": x.mean(), "median": x.median(), "min": x.min(), "max": x.max(),
                         "std_ddof1": x.std(ddof=1), "skewness": skew(x, bias=False),
                         "note": "giá trị đã chuẩn hóa; không diễn giải như số stars/forks thật"})
    return pd.DataFrame(rows)


def main() -> None:
    df = read_analysis()
    log.info("Số repo phân tích: %d", len(df))
    desc = describe_numeric(df, list(dict.fromkeys(cfg.ANALYSIS_NUMERIC + ["popularity", "log_stars", "log_forks"])))
    save_table(desc, "descriptive_stats.csv")
    for _, r in desc.iterrows():
        if r["variable"] in ("star_count", "forks_count"):
            log.info("%-12s mean=%.2f median=%.2f mode=%s std=%.2f IQR=%.2f skew=%.2f exKurt=%.2f outlier=%.2f%%",
                     r["variable"], r["mean"], r["median"], r["mode_rounded"], r["std_ddof1"], r["iqr"],
                     r["skewness"], r["excess_kurtosis_fisher"], r["outlier_pct_iqr"])
    save_table(categorical_counts(df), "categorical_value_counts.csv")
    save_table(percentile_table(df), "star_count_percentiles.csv")
    save_table(normalized_versions(df), "normalized_versions_descriptive.csv")
    log.info("Hoàn tất 03_descriptive_eda")


if __name__ == "__main__":
    main()
