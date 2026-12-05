"""Biểu đồ đánh giá (mục 5 kế hoạch). Mỗi hàm lưu PNG vào figures/ và trả về đường dẫn.

Notebook có thể gọi các hàm này rồi plt.show(). Script headless không cần backend hiển thị.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C


def _save(fig, name: str) -> Path:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_actual_vs_predicted(y_true, y_pred, name="actual_vs_predicted.png") -> Path:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.4)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", label="y = x (dự đoán hoàn hảo)")
    ax.set(title="Actual vs Predicted (tập Test)", xlabel="Giá trị thực tế (Popularity Score)",
           ylabel="Giá trị dự đoán")
    ax.legend()
    return _save(fig, name)


def plot_residuals(y_pred, residuals, name="residual_plot.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, s=8, alpha=0.4)
    ax.axhline(0, color="r", linestyle="--", label="Residual = 0")
    ax.set(title="Residual Plot (tập Test)", xlabel="Giá trị dự đoán",
           ylabel="Residual = thực tế - dự đoán")
    ax.legend()
    return _save(fig, name)


def plot_distribution(y_true, y_pred, name="distribution_plot.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(y_true, bins=40, density=True, alpha=0.5, label="Thực tế")
    ax.hist(y_pred, bins=40, density=True, alpha=0.5, label="Dự đoán")
    ax.set(title="Phân phối Popularity Score: thực tế và dự đoán", xlabel="Popularity Score",
           ylabel="Mật độ")
    ax.legend()
    return _save(fig, name)


def plot_model_comparison(df: pd.DataFrame, name="model_comparison.png") -> Path:
    """df cần các cột: label, test_r2, test_mae, test_rmse."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, col, title in zip(axes, ["test_r2", "test_mae", "test_rmse"], ["R² (Test)", "MAE (Test)", "RMSE (Test)"]):
        ax.barh(df["label"], df[col])
        ax.set(title=title)
    fig.suptitle("So sánh mô hình trên tập Test")
    return _save(fig, name)


def plot_cv_scores(df: pd.DataFrame, name="cross_validation.png") -> Path:
    """df dạng dài với cột: label, value (điểm từng fold). Hiển thị phân phối R² qua các fold."""
    labels = list(dict.fromkeys(df["label"]))
    data = [df.loc[df["label"] == l, "value"].to_numpy() for l in labels]
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(labels)), 5))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set(title="Cross Validation: R² theo fold (Train)", ylabel="R²")
    return _save(fig, name)


def plot_feature_importance(imp: pd.DataFrame, top: int = 15, name="feature_importance.png") -> Path:
    """imp cần các cột: feature, importance_mean, importance_std."""
    top_df = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_df["feature"], top_df["importance_mean"], xerr=top_df["importance_std"])
    ax.set(title="Permutation Importance (giảm R² khi xáo trộn feature)", xlabel="Mức giảm R² trung bình")
    return _save(fig, name)
