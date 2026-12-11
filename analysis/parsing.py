"""Parse và kiểm tra dữ liệu (Hướng dẫn chuẩn hóa mục 3).
Không âm thầm đổi giá trị lỗi thành 0: lỗi được đếm và ghi báo cáo."""
import ast
import json

import numpy as np
import pandas as pd


def parse_json_list(value):
    """JSON array đã escape trong CSV -> list. Chuỗi rỗng/NaN -> []."""
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        try:
            out = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return [t.strip() for t in text.split(",") if t.strip()]
    return list(out) if isinstance(out, (list, tuple)) else [out]


def to_bool01(series):
    """TRUE/FALSE, True/False, 1/0 -> 1/0 (không đưa vào TF-IDF)."""
    return series.astype(str).str.strip().str.upper().isin(["TRUE", "1", "YES"]).astype(int)


def coerce_numeric(series):
    """to_numeric với errors='coerce', đổi inf thành NaN."""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def numeric_quality_report(df, cols):
    """Kiểm tra missing, inf, giá trị không phải số, âm, outlier IQR và độ lệch cho từng cột số."""
    rows = []
    for c in cols:
        raw = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
        coerced = pd.to_numeric(raw, errors="coerce")
        inf_n = int(np.isinf(coerced.astype(float)).sum())
        num = coerced.replace([np.inf, -np.inf], np.nan)
        q1, q3 = num.quantile(0.25), num.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum()) if iqr == iqr else 0
        rows.append({
            "column": c,
            "n": int(len(num)),
            "missing": int(num.isna().sum()),
            "inf": inf_n,
            "non_numeric": int((raw.notna() & coerced.isna()).sum()),
            "negative": int((num < 0).sum()),
            "iqr_outliers": outliers,
            "skewness": float(num.skew()) if num.notna().sum() > 2 else np.nan,
        })
    return pd.DataFrame(rows)
