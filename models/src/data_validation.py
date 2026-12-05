"""Kiểm tra chất lượng dữ liệu trước khi training (mục 2.3 kế hoạch).

Suy luận phép biến đổi của từng dataset chuẩn hóa bằng cách hồi quy tuyến tính
giá trị đã xử lý theo giá trị raw trên cùng repo_id, rồi so với các phép chuẩn
hóa phổ biến (MinMax, Z-score, MaxAbs, identity). Kết quả được ghi ra JSON để
thành viên đối chiếu, thay vì giả định phương pháp.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def load_raw(path: Path | str = C.DATA_RAW) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có dataset raw: {path}. Hãy đặt file vào thư mục data/raw/.")
    df = pd.read_csv(path, low_memory=False)
    df[C.ID_COL] = df[C.ID_COL].astype(str)
    return df


def load_processed(version: str) -> pd.DataFrame:
    if version not in C.DATASET_FILES:
        raise KeyError(f"Phiên bản không hợp lệ: {version}. Chọn trong {list(C.DATASET_FILES)}")
    path = C.DATA_PROCESSED / C.DATASET_FILES[version]
    if not path.exists():
        raise FileNotFoundError(f"Chưa có dataset đã xử lý: {path}")
    df = pd.read_csv(path, low_memory=False)
    df[C.ID_COL] = df[C.ID_COL].astype(str)
    return df


def infer_transform(x, y, tol: float = 1e-4) -> dict:
    """Suy luận phép biến đổi giữa giá trị raw (x) và giá trị đã xử lý (y).

    Với mỗi phép biến đổi ứng viên, tính sai số lớn nhất giữa dự đoán và y.
    Phép nào có sai số <= tol (tương đối) thì được coi là khớp. Nếu có nhiều phép
    cùng khớp (ví dụ MinMax và MaxAbs khi min = 0) thì báo cả hai, không chọn bừa.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3 or np.std(x) == 0:
        return {"method": "không xác định (ít dữ liệu hoặc hằng số)", "slope": None, "intercept": None, "corr": None}

    slope, intercept = np.polyfit(x, y, 1)
    corr = float(np.corrcoef(x, y)[0, 1])
    mn, mx, mu = x.min(), x.max(), x.mean()
    sd0, sd1 = x.std(ddof=0), x.std(ddof=1)
    abs_max = np.abs(x).max()
    candidates = {
        "minmax": (1 / (mx - mn), -mn / (mx - mn)) if mx > mn else None,
        "zscore (ddof=0)": (1 / sd0, -mu / sd0),
        "zscore (ddof=1)": (1 / sd1, -mu / sd1),
        "maxabs": (1 / abs_max, 0.0) if abs_max > 0 else None,
        "identity": (1.0, 0.0),
    }
    scale = max(1.0, float(np.max(np.abs(y))))
    errors = {}
    for name, cand in candidates.items():
        if cand is None:
            continue
        ca, cb = cand
        errors[name] = float(np.max(np.abs(ca * x + cb - y))) / scale

    matched = [n for n, e in errors.items() if e <= tol]
    if corr <= 0.999 or not matched:
        method = "không khớp phép affine chuẩn (cần đọc code tạo dữ liệu)"
    elif len(matched) == 1:
        method = matched[0]
    else:
        method = " hoặc ".join(matched) + " (không phân biệt được với dữ liệu này)"
    return {"method": method, "slope": float(slope), "intercept": float(intercept), "corr": corr,
            "max_rel_error": {k: round(v, 8) for k, v in errors.items()}}


def validate_raw(raw: pd.DataFrame) -> dict:
    num = raw.select_dtypes("number")
    return {
        "rows": int(len(raw)),
        "cols": int(raw.shape[1]),
        "missing_expected_cols": [c for c in C.EXPECTED_RAW_COLS if c not in raw.columns],
        "repo_id_unique": bool(raw[C.ID_COL].is_unique),
        "duplicate_repo_id": int(raw[C.ID_COL].duplicated().sum()),
        "missing_values": {c: int(v) for c, v in raw.isna().sum().items() if v},
        "negative_values": {c: int((num[c] < 0).sum()) for c in num.columns if (num[c] < 0).any()},
    }


def validate_processed(raw: pd.DataFrame, proc: pd.DataFrame, version: str) -> dict:
    report: dict = {
        "version": version,
        "rows": int(len(proc)),
        "cols": int(proc.shape[1]),
        "repo_id_unique": bool(proc[C.ID_COL].is_unique),
        "repo_id_found_in_raw": float(proc[C.ID_COL].isin(raw[C.ID_COL]).mean()),
        "missing_values": {c: int(v) for c, v in proc.isna().sum().items() if v},
        "binned_columns": [c for c in proc.columns if C.is_binned_column(c)],
        "leakage_source_cols_present": [c for c in C.TARGET_SOURCE_COLS if c in proc.columns],
    }

    num_cols = [c for c in raw.select_dtypes("number").columns if c in proc.columns and c != C.ID_COL]
    merged = raw[[C.ID_COL, *num_cols]].merge(
        proc[[C.ID_COL, *num_cols]], on=C.ID_COL, suffixes=("_raw", "_proc")
    )
    report["rows_matched_raw"] = int(len(merged))

    columns: dict = {}
    for c in num_cols:
        x = pd.to_numeric(merged[f"{c}_raw"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(merged[f"{c}_proc"], errors="coerce").to_numpy(float)
        info = infer_transform(x, y)
        ys = y[np.isfinite(y)]
        info.update({
            "proc_min": float(ys.min()) if ys.size else None,
            "proc_max": float(ys.max()) if ys.size else None,
            "proc_mean": float(ys.mean()) if ys.size else None,
            "proc_std": float(ys.std()) if ys.size else None,
        })
        info["expectation_ok"] = _expectation_ok(version, ys)
        columns[c] = info
    report["columns"] = columns

    methods = Counter(v["method"] for v in columns.values())
    report["dominant_method"] = methods.most_common(1)[0][0] if methods else None
    report["sample_rows"] = merged.head(5).to_dict("records")
    return report


def _expectation_ok(version: str, values: np.ndarray) -> bool | None:
    """Kiểm tra kỳ vọng của từng phương pháp: MinMax trong [0,1]; Z-score mean≈0, std≈1."""
    if values.size == 0:
        return None
    if version == "minmax":
        return bool(values.min() >= -1e-9 and values.max() <= 1 + 1e-9)
    if version == "zscore":
        return bool(abs(values.mean()) < 0.05 and abs(values.std() - 1) < 0.05)
    return None  # phiên bản "scale": chưa biết kỳ vọng, dựa vào suy luận


def save_report(report: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
    return path
