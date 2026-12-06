"""Hàm hỗ trợ K-Means: chuẩn bị ma trận đặc trưng và đánh giá k."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils.plotting import safe_log1p


def build_matrix(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Đặc trưng: log1p cho biến đếm/ngày (không âm), điền median cho missing."""
    X = pd.DataFrame({f: safe_log1p(df[f]) for f in features}, index=df.index)
    return X.fillna(X.median())


def scale(X: pd.DataFrame) -> np.ndarray:
    """StandardScaler fit trên đúng tập dùng để cluster (không dùng dữ liệu khác)."""
    return StandardScaler().fit_transform(X)


def evaluate_k(Xs: np.ndarray, k_range, sample_idx: np.ndarray, seed: int) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(Xs)
        sil = silhouette_score(Xs[sample_idx], labels[sample_idx])
        rows.append({"k": k, "inertia": km.inertia_, "silhouette_sample": sil})
    return pd.DataFrame(rows)
