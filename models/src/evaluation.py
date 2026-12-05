"""Cross-validation, tuning bằng GridSearchCV, đánh giá Test và permutation importance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

from . import config as C
from .modeling import ModelSpec, build_estimator

SCORING = {
    "r2": "r2",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
}


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def cross_validate_models(specs: list[ModelSpec], X_train: pd.DataFrame, y_train: pd.Series, cv) -> dict:
    """CV 5-fold trên Train kèm GridSearch. Chọn tham số theo R² trung bình trên các fold.

    Tất cả mô hình dùng cùng object cv (cùng random_state) nên cùng chia fold, so sánh công bằng.
    """
    results: dict = {}
    for spec in specs:
        gs = GridSearchCV(
            build_estimator(spec),
            param_grid=spec.grid or {},
            scoring=SCORING,
            refit="r2",
            cv=cv,
            return_train_score=True,
            n_jobs=-1,
            error_score="raise",
        )
        gs.fit(X_train[spec.features], y_train)
        res = pd.DataFrame(gs.cv_results_)
        b = gs.best_index_
        n_splits = cv.get_n_splits()

        def _fold(metric, sign=1):
            return [sign * float(res.loc[b, f"split{k}_test_{metric}"]) for k in range(n_splits)]

        train_r2 = float(res.loc[b, "mean_train_r2"])
        cv_r2 = float(res.loc[b, "mean_test_r2"])
        summary = {
            "model": spec.name,
            "best_params": gs.best_params_,
            "cv_r2_mean": cv_r2,
            "cv_r2_std": float(res.loc[b, "std_test_r2"]),
            "cv_mae": float(-res.loc[b, "mean_test_mae"]),
            "cv_rmse": float(-res.loc[b, "mean_test_rmse"]),
            "cv_mse": float(-res.loc[b, "mean_test_mse"]),
            "train_r2_mean": train_r2,
            "overfit_gap_r2": train_r2 - cv_r2,   # Train - Validation: gap lớn gợi ý overfitting
        }
        results[spec.name] = {
            "estimator": gs.best_estimator_,
            "features": spec.features,
            "summary": summary,
            "fold_scores": {"r2": _fold("r2"), "mae": _fold("mae", -1), "rmse": _fold("rmse", -1)},
            "grid": res.assign(model=spec.name),
        }
    return results


def evaluate_on_test(cv_results: dict, X_test: pd.DataFrame, y_test: pd.Series):
    """Đánh giá Test MỘT LẦN sau khi đã chốt mô hình. Không dùng kết quả này để chọn mô hình."""
    rows, preds = [], {}
    for name, r in cv_results.items():
        y_hat = r["estimator"].predict(X_test[r["features"]])
        preds[name] = y_hat
        rows.append({"model": name, **{f"test_{k}": v for k, v in regression_metrics(y_test, y_hat).items()}})
    return pd.DataFrame(rows), preds


def permutation_importance_table(estimator, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Permutation importance trên dữ liệu đánh giá. Mô tả mức phụ thuộc của mô hình, không phải nhân quả."""
    r = permutation_importance(
        estimator, X, y, scoring="r2",
        n_repeats=C.PERMUTATION_REPEATS, random_state=C.RANDOM_STATE, n_jobs=1,
    )
    df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": r.importances_mean,
        "importance_std": r.importances_std,
    })
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
