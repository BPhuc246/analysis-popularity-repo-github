"""Pipeline tiền xử lý theo Hướng dẫn chuẩn hóa và Bai02/Bai06.

Mọi bước học tham số (imputer, scaler, one-hot, TF-IDF, multi-hot, polynomial) nằm trong Pipeline,
nên được fit lại trong từng fold CV và không rò rỉ sang holdout.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder,
                                   PolynomialFeatures, RobustScaler, StandardScaler)

from .config import BIN_COUNT, TREE_TOPICS_MAX_FEATURES
from .text_features import description_vectorizer, languages_vectorizer, topics_vectorizer

SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def log1p_strict(x):
    """log1p cho biến đếm không âm. Giá trị âm là lỗi dữ liệu nên ném lỗi, không đổi thành 0."""
    x = np.asarray(x, dtype=float)
    if x.size and np.nanmin(x) < 0:
        raise ValueError("log1p_strict: có giá trị âm trong biến đếm; kiểm tra dữ liệu")
    return np.log1p(x)


def _scaler(name):
    if name == "none":
        return None
    if name not in SCALERS:
        raise ValueError(f"scaler không hợp lệ: {name}; chọn trong {['none'] + list(SCALERS)}")
    return SCALERS[name]()


def _numeric_steps(scaler, log):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log1p", FunctionTransformer(log1p_strict)))
    sc = _scaler(scaler)
    if sc is not None:
        steps.append(("scale", sc))
    return Pipeline(steps)


class LinspaceBinner(BaseEstimator, TransformerMixin):
    """Bai02 mục 5: chia [min, max] thành n khoảng đều bằng linspace rồi one-hot.
    Giá trị ngoài miền học được gán vào bin đầu/cuối."""

    def __init__(self, n_bins=5):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.edges_ = []
        for col in X.T:
            lo, hi = np.nanmin(col), np.nanmax(col)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
                lo, hi = 0.0, 1.0
            self.edges_.append(np.linspace(lo, hi, self.n_bins + 1))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        blocks = []
        for j, edges in enumerate(self.edges_):
            col = X[:, j]
            idx = np.digitize(col, edges[1:-1])
            onehot = np.zeros((len(X), self.n_bins))
            valid = ~np.isnan(col)
            onehot[np.nonzero(valid)[0], idx[valid]] = 1.0
            blocks.append(onehot)
        return np.hstack(blocks)


class MultiHot(BaseEstimator, TransformerMixin):
    """Multi-hot cho cột list (languages). Vocabulary học từ train/fold."""

    def __init__(self, min_count=2):
        self.min_count = min_count

    @staticmethod
    def _items(lst):
        return [str(x) for x in lst] if isinstance(lst, (list, tuple)) else []

    def fit(self, X, y=None):
        counts = {}
        for lst in X:
            for t in set(self._items(lst)):
                counts[t] = counts.get(t, 0) + 1
        self.vocab_ = sorted(t for t, c in counts.items() if c >= self.min_count)
        self.index_ = {t: i for i, t in enumerate(self.vocab_)}
        return self

    def transform(self, X):
        out = np.zeros((len(X), len(self.vocab_)))
        for r, lst in enumerate(X):
            for t in self._items(lst):
                j = self.index_.get(t)
                if j is not None:
                    out[r, j] = 1.0
        return out


def build_preprocessor(spec, mode="linear", scaler="standard", log_counts=True,
                       language="multihot", use_description=False,
                       topics_max=1000, lang_min=2, simple_col=None):
    """mode:
      'simple' : một biến số, z-score (SLR)
      'linear' : scaler được chọn + bin (Bai02) + One-Hot + languages + TF-IDF topics (+ description)
      'poly'   : scaler được chọn + PolynomialFeatures trên spec.poly_cols (Bai06)
      'tree'   : không scale, không log (ExtraTrees, LightGBM, XGBoost, CatBoost)
      'tabpfn' : như tree, giới hạn số feature (<500)
    scaler: none | standard | robust | minmax.
    language: multihot | tfidf (TF-IDF trên chuỗi languages_text).
    """
    if language not in ("multihot", "tfidf"):
        raise ValueError(f"language không hợp lệ: {language}")

    if mode == "simple":
        return ColumnTransformer([("num", _numeric_steps("standard", False), [simple_col])], sparse_threshold=0)

    if mode in ("tree", "tabpfn"):
        scaler, log_counts = "none", False
        topics_max = min(topics_max, TREE_TOPICS_MAX_FEATURES)
    if mode == "tabpfn":
        topics_max, lang_min = min(topics_max, 100), max(lang_min, 20)

    if mode == "poly":
        if not spec.poly_cols:
            raise ValueError("spec.poly_cols rỗng: không thể tạo đa thức")
        return ColumnTransformer([
            ("poly", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", _scaler_step(scaler)),
                               ("poly", PolynomialFeatures(degree=1, include_bias=False))]),
             spec.poly_cols),
        ], sparse_threshold=0)

    linear = mode == "linear"
    parts = []
    if spec.count_cols:
        parts.append(("count", _numeric_steps(scaler, log_counts), spec.count_cols))
    if spec.num_cols:
        parts.append(("num", _numeric_steps(scaler, False), spec.num_cols))
    if linear and spec.bin_cols:
        parts.append(("bin", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("binner", LinspaceBinner(BIN_COUNT))]), spec.bin_cols))
    if spec.bool_cols:
        parts.append(("bool", SimpleImputer(strategy="most_frequent"), spec.bool_cols))
    if spec.cat_cols:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      spec.cat_cols))
    if language == "multihot" and spec.lang_col:
        parts.append(("lang", MultiHot(min_count=lang_min), spec.lang_col))
    if language == "tfidf":
        if not spec.lang_text_col:
            raise ValueError("language=tfidf nhưng spec.lang_text_col rỗng")
        parts.append(("lang_tfidf", languages_vectorizer(), spec.lang_text_col))
    if spec.topic_col:
        parts.append(("topics", topics_vectorizer(topics_max), spec.topic_col))
    if use_description:
        if not spec.desc_col:
            raise ValueError("use_description=True nhưng spec.desc_col rỗng (không có mô tả)")
        parts.append(("desc", description_vectorizer(), spec.desc_col))
    return ColumnTransformer(parts, sparse_threshold=0, remainder="drop")


def _scaler_step(name):
    sc = _scaler(name)
    return sc if sc is not None else FunctionTransformer(None)
