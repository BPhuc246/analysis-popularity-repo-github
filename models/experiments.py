"""Thí nghiệm E0–E5 theo Hướng dẫn chuẩn hóa mục 11.

Dùng cùng Train/CV folds cho mọi thí nghiệm. Mô hình: Ridge (đại diện tuyến tính, có alpha grid).
Chỉ dùng CV trên Train để so sánh; KHÔNG dùng Holdout để chọn cấu hình.

  E0 baseline   : không log, không scale, multi-hot languages, không description
  E1 standard   : log1p + StandardScaler
  E2 robust     : log1p + RobustScaler
  E3 minmax     : log1p + MinMaxScaler
  E4 description: scaler tốt nhất trong E1–E3 + thêm description TF-IDF
  E5 languages  : scaler đã chọn; so sánh multi-hot với TF-IDF languages
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.notebooks.chuan_hoa.transformers import build_preprocessor

SCORING = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}


def _run(name, spec, X, y, cv, alphas, scaler, log, language, use_description):
    pre = build_preprocessor(spec, mode="linear", scaler=scaler, log_counts=log,
                             language=language, use_description=use_description)
    pipe = Pipeline([("pre", pre), ("model", Ridge())])
    gs = GridSearchCV(pipe, {"model__alpha": alphas}, scoring=SCORING, refit="r2", cv=cv,
                      return_train_score=True, n_jobs=-1)
    t0 = time.time()
    gs.fit(X, y)
    i, r = gs.best_index_, gs.cv_results_
    cv_r2 = r["mean_test_r2"][i]
    train_r2 = r["mean_train_r2"][i]
    return {
        "experiment": name, "scaler": scaler, "log_counts": log, "language": language,
        "use_description": use_description, "best_alpha": gs.best_params_["model__alpha"],
        "cv_r2_mean": cv_r2, "cv_r2_std": r["std_test_r2"][i],
        "cv_mae_mean": -r["mean_test_mae"][i], "cv_rmse_mean": -r["mean_test_rmse"][i],
        "train_r2_mean": train_r2, "overfit_gap_r2": train_r2 - cv_r2,
        "runtime_seconds": round(time.time() - t0, 1),
    }


def run_experiments(spec, X, y, cv, quick=False):
    alphas = np.logspace(-3, 4, 8 if quick else 20)
    rows = [_run("E0_baseline", spec, X, y, cv, alphas, "none", False, "multihot", False)]
    scaled = {}
    for name, sc in [("E1_standard", "standard"), ("E2_robust", "robust"), ("E3_minmax", "minmax")]:
        row = _run(name, spec, X, y, cv, alphas, sc, True, "multihot", False)
        rows.append(row)
        scaled[sc] = row["cv_r2_mean"]
    best_scaler = max(scaled, key=scaled.get)

    if spec.desc_col:
        rows.append(_run("E4_description", spec, X, y, cv, alphas, best_scaler, True, "multihot", True))
        use_desc = rows[-1]["cv_r2_mean"] > scaled[best_scaler]
    else:
        use_desc = False
        rows.append({"experiment": "E4_description", "note": "bỏ qua: không có mô tả"})

    if spec.lang_text_col:
        rows.append(_run("E5a_languages_multihot", spec, X, y, cv, alphas, best_scaler, True, "multihot", use_desc))
        rows.append(_run("E5b_languages_tfidf", spec, X, y, cv, alphas, best_scaler, True, "tfidf", use_desc))
    table = pd.DataFrame(rows)
    table.attrs["best_scaler"] = best_scaler
    table.attrs["use_description"] = use_desc
    return table
