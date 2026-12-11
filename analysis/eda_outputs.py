"""Xuất các file EDA theo Hướng dẫn chuẩn hóa mục 9–10.

Mọi file EDA (NORMALIZE_DIR, ENCODE_DIR) được fit trên TOÀN dataset và đánh dấu EDA-only.
Không dùng các file này để báo cáo CV/Holdout; huấn luyện dùng Pipeline trong models/.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import save_npz
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import ENCODE_DIR, NORMALIZE_DIR, PREPROCESSING_MANIFEST_PATH, PROCESSED_DIR
from .parsing import numeric_quality_report
from .text_features import description_vectorizer, languages_vectorizer, primary_onehot, topics_vectorizer


def export_eda(df, features, spec, snapshot, normalize_dir=NORMALIZE_DIR, encode_dir=ENCODE_DIR,
               meta_dir=PROCESSED_DIR):
    """normalize_dir: file numeric chuẩn hóa (chuan_hoa/). encode_dir: TF-IDF và One-Hot (chuyen_doi_phan_loai/).
    meta_dir: metadata và manifest. Tất cả là EDA-only."""
    normalize_dir, encode_dir, meta_dir = Path(normalize_dir), Path(encode_dir), Path(meta_dir)
    for d in (normalize_dir, encode_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)
    written, notes = [], []

    # 1. Numeric sau parse, trước scaling
    raw_cols = spec.count_cols + spec.num_cols
    raw = features[raw_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    raw.to_csv(normalize_dir / "eda_numeric_raw.csv", index=False)
    written.append("eda_numeric_raw.csv")

    # 2. Biến đếm sau log1p (kiểm tra âm trước khi log, không âm thầm đổi thành 0)
    counts = features[spec.count_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if spec.count_cols:
        imputed = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(counts), columns=spec.count_cols)
        if (imputed < 0).any().any():
            raise ValueError("Biến đếm có giá trị âm; sửa dữ liệu trước khi log1p")
        logged = np.log1p(imputed)
        logged.to_csv(normalize_dir / "eda_numeric_log1p.csv", index=False)
        written.append("eda_numeric_log1p.csv")
        # 3. Ba cách scale trên log1p (EDA-only, fit trên toàn dataset)
        for fname, sc in {"eda_numeric_minmax.csv": MinMaxScaler(),
                          "eda_numeric_zscore.csv": StandardScaler(),
                          "eda_numeric_robust.csv": RobustScaler()}.items():
            pd.DataFrame(sc.fit_transform(logged), columns=spec.count_cols).to_csv(normalize_dir / fname, index=False)
            written.append(fname)

    # 4. TF-IDF cho topics, languages, description (sparse .npz + tên token)
    text_specs = [("topics", topics_vectorizer(), spec.topic_col),
                  ("languages", languages_vectorizer(), spec.lang_text_col),
                  ("description", description_vectorizer(), spec.desc_col)]
    for name, vec, col in text_specs:
        if not col:
            notes.append(f"bỏ tfidf_{name}: không có cột")
            continue
        text = features[col].fillna("").astype(str)
        if text.str.len().sum() == 0:
            notes.append(f"bỏ tfidf_{name}: toàn bộ văn bản rỗng")
            continue
        try:
            mat = vec.fit_transform(text).tocsr()
        except ValueError as e:
            notes.append(f"bỏ tfidf_{name}: {e}")
            continue
        save_npz(encode_dir / f"tfidf_{name}.npz", mat)
        pd.DataFrame({"token": vec.get_feature_names_out()}).to_csv(encode_dir / f"tfidf_{name}_features.csv", index=False)
        written += [f"tfidf_{name}.npz", f"tfidf_{name}_features.csv"]

    # 5. One-Hot cho primary_language
    if "primary_language" in spec.cat_cols:
        oh = primary_onehot()
        mat = oh.fit_transform(features[["primary_language"]]).tocsr()
        save_npz(encode_dir / "onehot_primary_language.npz", mat)
        pd.DataFrame({"category": oh.get_feature_names_out(["primary_language"])}).to_csv(
            encode_dir / "feature_names.csv", index=False)
        written += ["onehot_primary_language.npz", "feature_names.csv"]

    # 6. Metadata nối kết quả dự đoán, không phải X
    meta = df[["repo_id", "full_name", "popularity"]].copy()
    meta.to_csv(meta_dir / "github_model_input_metadata.csv", index=False)
    written.append("github_model_input_metadata.csv")

    # 7. Báo cáo chất lượng numeric
    numeric_quality_report(features, raw_cols).to_csv(meta_dir / "numeric_quality_report.csv", index=False)
    written.append("numeric_quality_report.csv")

    manifest = {
        "eda_only": True,
        "note": "Các file EDA fit trên toàn dataset. Không dùng để đánh giá CV/Holdout.",
        "snapshot_utc": str(snapshot),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
        "params": {
            "tfidf_topics": {"token_pattern": "(?u)\\b[\\w-]+\\b", "min_df": 2, "max_features": 1000, "norm": "l2"},
            "tfidf_languages": {"token_pattern": "(?u)\\b[\\w.+#-]+\\b", "min_df": 2, "max_features": 300, "norm": "l2"},
            "tfidf_description": {"stop_words": "english", "ngram_range": [1, 2], "min_df": 2,
                                  "max_features": 2000, "sublinear_tf": True, "norm": "l2"},
            "log1p_columns": spec.count_cols,
            "scalers": ["minmax", "zscore (StandardScaler)", "robust (RobustScaler)"],
        },
        "files": written,
        "normalize_dir": str(normalize_dir),
        "encode_dir": str(encode_dir),
        "skipped": notes,
    }
    with open(PREPROCESSING_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    return manifest
