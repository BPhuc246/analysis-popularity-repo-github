"""Làm sạch và tạo bảng feature dùng chung cho huấn luyện.

Quy trình (Bai01 kiểu dữ liệu, Bai02 xử lý khuyết, Bai05 thống kê/IQR/Pearson):
  1. Chỉ giữ repo enrichment_status = ok. NOT_FOUND và error không đưa vào huấn luyện.
  2. Loại trùng repo_id, ép kiểu số và ngày, bỏ repo thiếu star/forks (nguồn của target).
  3. Tạo cờ README/has_issues/has_wiki và snapshot thời gian cố định (max collected_at).
  4. build_features() một lần, tạo target popularity.
  5. Bỏ cột feature toàn NaN (ghi vào manifest), lập FeatureSpec.
  6. Xuất:
       github_clean.csv         dữ liệu đã làm sạch (chưa tạo feature)
       github_features.csv      repo_id, full_name, popularity, các feature
       feature_manifest.json    schema, snapshot, cột bị bỏ, số dòng
       eda_report.csv           thống kê mô tả, khuyết, IQR, Pearson
Huấn luyện chỉ đọc github_features.csv và manifest, không tạo lại feature.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CLEAN_PATH, DATE_COLS, EDA_PATH, FEATURES_PATH, LANG_COL, MANIFEST_PATH,
                    NEW_GITHUB_COLS, OK, RAW_V2_PATH, SAMPLE_V2_PATH)
from .eda_outputs import export_eda
from .features import build_features, make_spec, make_target

BASE_NUMERIC = ["star_count", "forks_count", "open_issues_count", "size_kb"]
STATUS_COL = "enrichment_status"


def _flag(series):
    return series.astype(str).str.strip().str.upper().isin(["TRUE", "1", "YES"]).astype(int)


def _readme_present(series):
    t = series.fillna("").astype(str).str.strip().str.upper()
    is_flag = t.isin(["TRUE", "FALSE", "1", "0", ""])
    return np.where(is_flag, t.isin(["TRUE", "1"]), True).astype(int)


def clean(df):
    log = {"rows_raw": len(df)}
    if STATUS_COL not in df.columns:
        df[STATUS_COL] = OK
        log["warning"] = "không có enrichment_status: coi tất cả là ok"
    status = df[STATUS_COL].fillna("pending")
    log["status_counts"] = {k: int(v) for k, v in status.value_counts().items()}
    df = df[status.eq(OK)].copy()

    df = df.drop_duplicates(subset="repo_id", keep="first")
    for c in BASE_NUMERIC + NEW_GITHUB_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in DATE_COLS:
        if c not in df.columns:
            df[c] = pd.NaT
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")

    n0 = len(df)
    df = df.dropna(subset=["star_count", "forks_count"])
    log["dropped_missing_target"] = int(n0 - len(df))

    df["read_me_present"] = _readme_present(df.get("read_me", pd.Series("", index=df.index)))
    df["has_issues_flag"] = _flag(df.get("has_issues", pd.Series("FALSE", index=df.index)).fillna("FALSE"))
    df["has_wiki_flag"] = _flag(df.get("has_wiki", pd.Series("FALSE", index=df.index)).fillna("FALSE"))
    df = df.reset_index(drop=True)
    log["rows_clean"] = len(df)
    return df, log


def eda_report(df):
    numeric = [c for c in BASE_NUMERIC + NEW_GITHUB_COLS if c in df.columns]
    rows = []
    for c in numeric:
        s = df[c].astype(float)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr == iqr else 0
        rows.append({
            "column": c, "missing": int(s.isna().sum()), "missing_pct": round(s.isna().mean() * 100, 2),
            "mean": s.mean(), "std": s.std(), "min": s.min(), "q1": q1, "median": s.median(),
            "q3": q3, "max": s.max(), "iqr_outliers": outliers,
            "pearson_with_popularity": s.corr(df["popularity"]) if "popularity" in df else np.nan,
            "used_as_feature": c not in ("star_count", "forks_count"),
        })
    return pd.DataFrame(rows)


def main(input_path=None):
    if input_path is None:
        input_path = RAW_V2_PATH if RAW_V2_PATH.exists() else SAMPLE_V2_PATH
    raw = pd.read_csv(input_path)
    df, log = clean(raw)
    if len(df) == 0:
        raise SystemExit(f"Không còn repo nào sau khi làm sạch: {log}")

    df["popularity"] = make_target(df).values
    snapshot = df["collected_at"].max()           # một snapshot cố định cho cả dataset
    features = build_features(df, snapshot)

    dropped_log = []
    spec = make_spec(features, dropped_log)
    keep_cols = spec.all_columns()
    table = pd.concat([df[["repo_id", "full_name", "popularity"]], features[keep_cols]], axis=1)
    table[LANG_COL] = table[LANG_COL].map(lambda xs: json.dumps(list(xs)))   # lưu list dạng JSON

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    table.to_csv(FEATURES_PATH, index=False)
    eda_report(df).to_csv(EDA_PATH, index=False)
    eda_manifest = export_eda(df, features, spec, snapshot)

    manifest = {
        "target": "popularity_v1 = (rank_pct(star_count)+rank_pct(forks_count))/2",
        "snapshot_utc": str(snapshot),
        "rows": int(len(table)),
        "log": log,
        "spec": spec.__dict__,
        "dropped_columns": dropped_log,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)

    print(f"[clean] {log}")
    for d in dropped_log:
        print(f"[clean] bỏ cột {d['column']}: {d['reason']}")
    print(f"[clean] đã lưu {FEATURES_PATH.name} ({len(table)} dòng, {len(keep_cols)} feature) và {MANIFEST_PATH.name}")
    print(f"[clean] EDA: {len(eda_manifest['files'])} file, bỏ qua: {eda_manifest['skipped'] or 'không'}")
    return table


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
