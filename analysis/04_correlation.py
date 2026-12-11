"""Giai đoạn 3 (tương quan) - Pearson và Spearman (Deliverable D3, phần tương quan).

- Pearson đo quan hệ tuyến tính; Spearman đo quan hệ đơn điệu trên thứ hạng (bền với ngoại lệ).
- Báo cáo hệ số, p-value, cỡ mẫu, mức độ mạnh yếu (Cohen 1988) và p-value hiệu chỉnh Holm.
- Không đưa repo_id/owner/repo_name/full_name vào ma trận.
- Kiểm chứng: Pearson và Spearman không đổi qua phép biến đổi affine (MinMax, Z-score, MaxAbs),
  nên ma trận tương quan của ba bản chuẩn hóa phải trùng raw; sai khác được ghi lại.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_analysis, read_processed, save_table  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.plotting import safe_log1p  # noqa: E402
from utils.stats_tests import cohen_strength, holm  # noqa: E402

log = get_logger("04_correlation")

PAIRS = [
    ("star_count", "open_issues_count"),
    ("star_count", "size_kb"),
    ("star_count", "repo_age_days"),
    ("star_count", "days_since_push"),
    ("forks_count", "open_issues_count"),
    ("forks_count", "size_kb"),
    ("forks_count", "repo_age_days"),
    ("forks_count", "days_since_push"),
    ("star_count", "forks_count"),
]


def numeric_matrix(df: pd.DataFrame) -> pd.DataFrame:
    m = df[cfg.ANALYSIS_NUMERIC].apply(pd.to_numeric, errors="coerce")
    const = [c for c in m.columns if m[c].nunique(dropna=True) < 2]
    if const:
        log.warning("Bỏ biến hằng số khỏi ma trận tương quan: %s", const)
        m = m.drop(columns=const)
    return m


def pair_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for x_col, y_col in PAIRS:
        for scale in ("raw", "log1p"):
            x = pd.to_numeric(df[x_col], errors="coerce")
            y = pd.to_numeric(df[y_col], errors="coerce")
            if scale == "log1p":
                x, y = safe_log1p(x), safe_log1p(y)
            d = pd.DataFrame({"x": x.to_numpy(), "y": y.to_numpy()}).dropna()
            if len(d) < 3:
                continue
            r, p_r = pearsonr(d["x"], d["y"])
            rho, p_s = spearmanr(d["x"], d["y"])
            rows.append({"x": x_col, "y": y_col, "scale": scale, "n": len(d),
                         "pearson_r": r, "pearson_p": p_r, "spearman_rho": rho, "spearman_p": p_s,
                         "strength_spearman": cohen_strength(rho)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["spearman_p_holm"] = holm(out["spearman_p"].to_numpy())
        out["note"] = "với n lớn, p-value nhỏ có thể đi kèm |r| nhỏ; đọc hệ số cùng cỡ mẫu"
    return out


def invariance_check(df: pd.DataFrame, m_raw: pd.DataFrame) -> pd.DataFrame:
    """So sánh Spearman của từng bản chuẩn hóa với raw trên các cột có mặt ở cả hai."""
    rows = []
    raw_sp = m_raw.corr(method="spearman")
    for version in cfg.PROCESSED_FILES:
        try:
            proc = read_processed(version)
        except FileNotFoundError:
            continue
        cols = [c for c in cfg.RAW_COUNT_COLS if c in proc.columns and c in m_raw.columns]
        proc_u = proc.drop_duplicates(cfg.ID_COL, keep="first")
        merged = df[[cfg.ID_COL, *cols]].merge(proc_u[[cfg.ID_COL, *cols]], on=cfg.ID_COL, suffixes=("", "_proc"))
        mp = pd.DataFrame({c: pd.to_numeric(merged[f"{c}_proc"], errors="coerce") for c in cols})
        mr = pd.DataFrame({c: pd.to_numeric(merged[c], errors="coerce") for c in cols})
        # So sánh trên đúng cùng một tập hàng đầy đủ ở cả hai bên (phép affine giữ nguyên vị trí NaN)
        keep = mr.notna().all(axis=1) & mp.notna().all(axis=1)
        mr, mp = mr[keep], mp[keep]
        merged = merged[keep]
        sp_raw = mr.corr(method="spearman")
        sp_proc = mp.corr(method="spearman")
        diff = float(np.nanmax(np.abs(sp_raw.values - sp_proc.values)))
        pr_raw = mr.corr(method="pearson")
        pr_proc = mp.corr(method="pearson")
        diff_p = float(np.nanmax(np.abs(pr_raw.values - pr_proc.values)))
        rows.append({"version": version, "columns": ", ".join(cols), "n_matched": len(merged),
                     "max_abs_diff_spearman_vs_raw": diff, "max_abs_diff_pearson_vs_raw": diff_p,
                     "conclusion": "trùng raw (phép affine không đổi tương quan)" if max(diff, diff_p) < 1e-6
                     else "khác raw: log1p trước scaler có thể đổi Pearson; kiểm tra reconstruction ở bước 01"})
    _ = raw_sp
    return pd.DataFrame(rows)


def main() -> None:
    df = read_analysis()
    df = df[df["analysis_valid"] == 1]
    m = numeric_matrix(df)
    pear = m.corr(method="pearson")
    spear = m.corr(method="spearman")
    save_table(pear, "correlation_pearson.csv", index=True)
    save_table(spear, "correlation_spearman.csv", index=True)
    pairs = pair_table(df)
    save_table(pairs, "correlation_pairs.csv")
    for _, r in pairs.iterrows():
        log.info("%s ~ %s [%s] n=%d | r=%.3f (p=%.2g) | ρ=%.3f (p_Holm=%.2g) → %s",
                 r["x"], r["y"], r["scale"], r["n"], r["pearson_r"], r["pearson_p"],
                 r["spearman_rho"], r["spearman_p_holm"], r["strength_spearman"])
    inv = invariance_check(df, m)
    save_table(inv, "correlation_invariance_check.csv")
    for _, r in inv.iterrows():
        log.info("Kiểm chứng [%s]: %s (max sai khác Spearman = %.2g)", r["version"], r["conclusion"],
                 r["max_abs_diff_spearman_vs_raw"])
    log.info("Hoàn tất 04_correlation")


if __name__ == "__main__":
    main()
