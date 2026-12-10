"""Hàm thống kê: Welch ANOVA, eta², Games-Howell, Tukey, Holm, IQR, suy luận phép scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def welch_anova(groups: list) -> tuple:
    """Welch ANOVA (Welch 1951). Trả về (F, df1, df2, p)."""
    groups = [np.asarray(g, dtype=float) for g in groups]
    k = len(groups)
    n = np.array([len(g) for g in groups], dtype=float)
    m = np.array([g.mean() for g in groups])
    v = np.array([g.var(ddof=1) for g in groups])
    if k < 2 or np.any(n < 2) or np.any(v == 0):
        return np.nan, np.nan, np.nan, np.nan
    w = n / v
    W = w.sum()
    m_w = (w * m).sum() / W
    a = (w * (m - m_w) ** 2).sum() / (k - 1)
    tmp = ((1 - w / W) ** 2 / (n - 1)).sum()
    b = 2 * (k - 2) / (k ** 2 - 1) * tmp
    F = a / (1 + b)
    df1 = k - 1
    df2 = (k ** 2 - 1) / (3 * tmp)
    return float(F), float(df1), float(df2), float(stats.f.sf(F, df1, df2))


def eta_squared(groups: list) -> float:
    """eta² = SS_giữa / SS_tổng."""
    allv = np.concatenate([np.asarray(g, dtype=float) for g in groups])
    grand = allv.mean()
    ss_total = ((allv - grand) ** 2).sum()
    ss_between = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups)
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def holm(pvalues) -> np.ndarray:
    """Hiệu chỉnh Holm cho nhiều kiểm định (giữ NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.where(~np.isnan(p))[0]
    if valid.size == 0:
        return out
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        out[idx] = min(running, 1.0)
    return out


def games_howell(groups: list, labels: list) -> pd.DataFrame:
    """Games-Howell: hậu kiểm từng cặp, không giả định phương sai bằng nhau."""
    k = len(groups)
    means = [np.mean(g) for g in groups]
    vars_ = [np.var(g, ddof=1) for g in groups]
    ns = [len(g) for g in groups]
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            se2 = vars_[i] / ns[i] + vars_[j] / ns[j]
            if se2 <= 0:
                continue
            q = abs(means[i] - means[j]) / np.sqrt(se2 / 2)
            df_ij = se2 ** 2 / ((vars_[i] / ns[i]) ** 2 / (ns[i] - 1) + (vars_[j] / ns[j]) ** 2 / (ns[j] - 1))
            p = float(stats.studentized_range.sf(q, k, df_ij))
            rows.append({"group_1": labels[i], "group_2": labels[j], "mean_diff": means[i] - means[j],
                         "statistic": q, "p_raw": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_adj_holm"] = holm(out["p_raw"].to_numpy())
    return out


def tukey_pairs(groups: list, labels: list) -> pd.DataFrame:
    """Tukey HSD (scipy). Chỉ dùng khi phương sai nhóm xấp xỉ bằng nhau."""
    res = stats.tukey_hsd(*groups)
    rows = []
    k = len(groups)
    for i in range(k):
        for j in range(i + 1, k):
            rows.append({"group_1": labels[i], "group_2": labels[j],
                         "mean_diff": float(np.mean(groups[i]) - np.mean(groups[j])),
                         "statistic": float(res.statistic[i, j]), "p_raw": float(res.pvalue[i, j]),
                         "p_adj_holm": np.nan})
    out = pd.DataFrame(rows)
    out["p_adj_holm"] = holm(out["p_raw"].to_numpy())
    return out


def iqr_bounds(s: pd.Series) -> tuple:
    s = pd.to_numeric(s, errors="coerce").dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def cohen_strength(r: float) -> str:
    """Ngưỡng tham khảo của Cohen (1988) cho hệ số tương quan."""
    if r is None or np.isnan(r):
        return "không xác định"
    a = abs(r)
    if a < 0.1:
        return "rất yếu"
    if a < 0.3:
        return "yếu"
    if a < 0.5:
        return "trung bình"
    return "mạnh"


def infer_transform(x, y, tol: float = 1e-4) -> dict:
    """Suy luận phép biến đổi giữa giá trị raw (x) và giá trị chuẩn hóa (y).

    Sai số tương đối lớn nhất giữa dự đoán của từng ứng viên và y; ứng viên có sai số <= tol được chấp nhận.
    Nhiều ứng viên cùng khớp (ví dụ MinMax và MaxAbs khi min = 0) được báo là không phân biệt được.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3 or np.std(x) == 0:
        return {"method": "không xác định (ít dữ liệu hoặc hằng số)", "max_rel_error": {}}
    mn, mx, mu = x.min(), x.max(), x.mean()
    sd0, sd1 = x.std(ddof=0), x.std(ddof=1)
    amax = np.abs(x).max()
    cands = {
        "minmax": (1 / (mx - mn), -mn / (mx - mn)) if mx > mn else None,
        "zscore (ddof=0)": (1 / sd0, -mu / sd0),
        "zscore (ddof=1)": (1 / sd1, -mu / sd1),
        "maxabs": (1 / amax, 0.0) if amax > 0 else None,
        "identity": (1.0, 0.0),
    }
    scale = max(1.0, float(np.max(np.abs(y))))
    errors = {}
    for name, c in cands.items():
        if c is None:
            continue
        errors[name] = float(np.max(np.abs(c[0] * x + c[1] - y))) / scale
    exact = [n for n, e in errors.items() if e <= 1e-9]
    if len(exact) == 1:
        matched = exact                      # chỉ một ứng viên khớp chính xác: xác định rõ
    else:
        matched = [n for n, e in errors.items() if e <= tol]
    if not matched:
        method = "không khớp phép affine chuẩn (cần đọc code tạo dữ liệu)"
    elif len(matched) == 1:
        method = matched[0]
    else:
        method = " hoặc ".join(matched) + " (không phân biệt được với dữ liệu này)"
    return {"method": method, "max_rel_error": {k: float(f"{v:.3g}") for k, v in errors.items()}}
