"""Các mô hình ứng viên.

Slide 6 (Bai06): Simple Linear, Multiple Linear, Polynomial Ridge (Pipeline).
Slide 7 (Bai07): Ridge với Grid Search theo dãy alpha leo thang.
Bổ sung: ElasticNet, LightGBM, XGBoost, CatBoost, TabPFN, ExtraTrees.
Baseline: Dummy Mean (không tham gia chọn mô hình).
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.notebooks.chuan_hoa.config import RANDOM_STATE
from preprocessing.notebooks.chuan_hoa.transformers import build_preprocessor


@dataclass
class Candidate:
    name: str
    estimator: Any
    param_grid: Optional[Dict[str, Any]] = None
    group: str = ""           # nhóm để ghi trong báo cáo


def _pipe(spec, model, mode, **kw):
    return Pipeline([("pre", build_preprocessor(spec, mode=mode, **kw)), ("model", model)])


def best_single_feature(spec, X_train, y_train):
    """Bai05: chọn biến số có |Pearson| lớn nhất với target, CHỈ trên tập train."""
    cols = [c for c in spec.numeric_cols() if c in X_train.columns]
    corrs = {c: abs(X_train[c].astype(float).corr(y_train)) for c in cols}
    corrs = {c: v for c, v in corrs.items() if v == v}  # bỏ NaN
    return max(corrs, key=corrs.get)


def get_candidates(spec, X_train, y_train, quick=False, skip=(), scaler="standard",
                   language="multihot", use_description=False):
    """scaler/language/use_description áp dụng cho các mô hình tuyến tính (Linear, Poly, Ridge, ElasticNet).
    Mô hình cây không dùng scaler và không dùng TF-IDF mô tả trong cấu hình này."""
    n_est = 150 if quick else 400
    simple_col = best_single_feature(spec, X_train, y_train)
    lin = dict(scaler=scaler, language=language, use_description=use_description)
    cands = [
        Candidate("Dummy Mean", _pipe(spec, DummyRegressor(strategy="mean"), "tree"), group="baseline"),
        Candidate("Simple Linear", _pipe(spec, LinearRegression(), "simple", simple_col=simple_col),
                  group="slide6", ),
        Candidate("Multiple Linear", _pipe(spec, LinearRegression(), "linear", **lin), group="slide6"),
        Candidate("Polynomial Ridge", _pipe(spec, Ridge(), "poly", scaler=scaler),
                  {"pre__poly__poly__degree": [1, 2, 3], "model__alpha": np.logspace(-2, 3, 15)},
                  group="slide6"),
        Candidate("Ridge", _pipe(spec, Ridge(), "linear", **lin),
                  {"model__alpha": np.logspace(-3, 4, 30)}, group="slide7"),
        Candidate("ElasticNet", _pipe(spec, ElasticNet(max_iter=5000), "linear", **lin),
                  {"model__alpha": np.logspace(-4, 0, 15), "model__l1_ratio": [0.1, 0.5, 0.9]},
                  group="bo_sung"),
        Candidate("ExtraTrees", _pipe(spec, ExtraTreesRegressor(n_estimators=n_est, random_state=RANDOM_STATE, n_jobs=1), "tree"),
                  {"model__max_features": [0.3, 0.5, 0.8], "model__min_samples_leaf": [3, 5, 10, 20],
                   "model__max_depth": [None, 12, 20]}, group="bo_sung"),
    ]

    try:
        from lightgbm import LGBMRegressor
        cands.append(Candidate("LightGBM", _pipe(spec, LGBMRegressor(
            n_estimators=n_est, subsample_freq=1, random_state=RANDOM_STATE, n_jobs=1, verbose=-1), "tree"),
            {"model__learning_rate": [0.02, 0.05, 0.1], "model__num_leaves": [15, 31, 63],
             "model__min_child_samples": [10, 20, 50], "model__subsample": [0.7, 0.9],
             "model__colsample_bytree": [0.5, 0.8], "model__reg_lambda": [0, 1, 5]}, group="bo_sung"))
    except ImportError:
        print("[models] bỏ qua LightGBM: chưa cài lightgbm")

    try:
        from xgboost import XGBRegressor
        cands.append(Candidate("XGBoost", _pipe(spec, XGBRegressor(
            n_estimators=n_est, tree_method="hist", n_jobs=1, random_state=RANDOM_STATE, verbosity=0), "tree"),
            {"model__max_depth": [4, 6, 8], "model__learning_rate": [0.03, 0.05, 0.1],
             "model__subsample": [0.7, 0.9], "model__colsample_bytree": [0.5, 0.8],
             "model__min_child_weight": [1, 5, 10], "model__reg_lambda": [1, 5]}, group="bo_sung"))
    except ImportError:
        print("[models] bỏ qua XGBoost: chưa cài xgboost")

    try:
        from catboost import CatBoostRegressor
        cands.append(Candidate("CatBoost", _pipe(spec, CatBoostRegressor(
            iterations=n_est, verbose=0, random_seed=RANDOM_STATE, thread_count=1,
            allow_writing_files=False), "tree"),
            {"model__depth": [4, 6, 8], "model__learning_rate": [0.03, 0.05, 0.1],
             "model__l2_leaf_reg": [1, 3, 10]}, group="bo_sung"))
    except ImportError:
        print("[models] bỏ qua CatBoost: chưa cài catboost")

    try:
        from tabpfn import TabPFNRegressor
        cands.append(Candidate("TabPFN", _pipe(spec, TabPFNRegressor(random_state=RANDOM_STATE), "tabpfn"),
                               group="bo_sung"))
    except ImportError:
        print("[models] bỏ qua TabPFN: chưa cài tabpfn")

    return [c for c in cands if c.name not in skip]
