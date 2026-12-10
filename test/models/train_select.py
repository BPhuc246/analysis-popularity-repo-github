"""Huấn luyện ứng viên trên Train (5-fold CV, Grid/Random Search), chọn TOP-5 theo mục tiêu
CV R² > 0.7 và CV MAE < 0.3, rồi đánh giá Holdout Test MỘT lần cho 5 mô hình đã chọn.

  python models/train_select.py                  # đọc github_features.csv + manifest từ preprocessing
  python models/train_select.py --quick          # kiểm tra nhanh
  python models/train_select.py --skip TabPFN
"""
import argparse
import json
import sys
import time
from pathlib import Path

import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate, train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import (CV_FOLDS, FEATURES_PATH, FIGURE_DIR, FORBIDDEN_FEATURES, MAE_THRESHOLD, MANIFEST_PATH,
                    MODEL_DIR, N_ITER, OUTPUT_DIR, R2_THRESHOLD, RANDOM_STATE, TARGET_VERSION, TEST_SIZE,
                    TOP_K)
from models.candidates import get_candidates
from preprocessing.bonus.features import FeatureSpec, parse_list

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SCORING = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}


def _format_duration(seconds):
    """Đổi số giây thành định dạng dễ đọc."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _planned_fits(cand, cv, n_iter):
    """Ước lượng số lần fit của một ứng viên, bao gồm refit cuối."""
    n_splits = cv.get_n_splits()
    if cand.param_grid is None:
        return n_splits + 1, "CV"
    n_combo = int(np.prod([len(v) for v in cand.param_grid.values()]))
    if n_combo <= 60:
        return n_combo * n_splits + 1, f"Grid Search: {n_combo} tổ hợp"
    n_trials = min(n_iter, n_combo)
    return n_trials * n_splits + 1, f"Randomized Search: {n_trials}/{n_combo} tổ hợp"


def evaluate_candidate(cand, X, y, cv, n_iter):
    t0 = time.time()
    n_splits = cv.get_n_splits()
    if cand.param_grid is None:
        print(f"   [CV] {n_splits} folds + 1 lần fit cuối", flush=True)
        res = cross_validate(
            cand.estimator, X, y, cv=cv, scoring=SCORING,
            return_train_score=True, n_jobs=-1, verbose=2
        )
        print("   [refit] Huấn luyện lại trên toàn bộ Train...", flush=True)
        est = clone(cand.estimator).fit(X, y)
        m = {"cv_r2_mean": res["test_r2"].mean(), "cv_r2_std": res["test_r2"].std(),
             "cv_mae_mean": -res["test_mae"].mean(), "cv_rmse_mean": -res["test_rmse"].mean(),
             "train_r2_mean": res["train_r2"].mean(), "best_params": "{}", "search": "none"}
    else:
        # Dưới 60 tổ hợp dùng GridSearch (đầy đủ), còn lại dùng RandomizedSearch (Bai07 Grid Search)
        n_combo = int(np.prod([len(v) for v in cand.param_grid.values()]))
        n_trials = n_combo if n_combo <= 60 else min(n_iter, n_combo)
        total_fits = n_trials * n_splits + 1  # +1 cho refit trên toàn bộ Train
        print(
            f"   [{ 'Grid' if n_combo <= 60 else 'Randomized' } Search] "
            f"{n_trials} tổ hợp × {n_splits} folds + 1 refit "
            f"= {total_fits} lần fit",
            flush=True
        )
        # verbose=3 hiển thị từng fold/từng tổ hợp tham số đang được thử.
        common = dict(
            scoring=SCORING, refit="r2", cv=cv, return_train_score=True,
            n_jobs=-1, verbose=3, pre_dispatch="2*n_jobs"
        )
        if n_combo <= 60:
            search = GridSearchCV(cand.estimator, cand.param_grid, **common)
            kind = "grid"
        else:
            search = RandomizedSearchCV(
                cand.estimator, cand.param_grid, n_iter=n_iter,
                random_state=RANDOM_STATE, **common
            )
            kind = "random"
        search.fit(X, y)
        i, r = search.best_index_, search.cv_results_
        est = search.best_estimator_
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
        m = {"cv_r2_mean": r["mean_test_r2"][i], "cv_r2_std": r["std_test_r2"][i],
             "cv_mae_mean": -r["mean_test_mae"][i], "cv_rmse_mean": -r["mean_test_rmse"][i],
             "train_r2_mean": r["mean_train_r2"][i], "best_params": str(params), "search": kind}
    m["overfit_gap_r2"] = m["train_r2_mean"] - m["cv_r2_mean"]
    m["runtime_seconds"] = round(time.time() - t0, 1)
    return est, m


def plot_top1(y_true, y_pred, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_true, y_pred, s=8, alpha=0.4)
    axes[0].plot([0, 1], [0, 1], "r--")
    axes[0].set(xlabel="Actual", ylabel="Predicted", title=f"Actual vs Predicted - {name}")
    resid = np.asarray(y_true) - np.asarray(y_pred)
    axes[1].scatter(y_pred, resid, s=8, alpha=0.4)
    axes[1].axhline(0, color="k", ls="--")
    axes[1].set(xlabel="Predicted", ylabel="Residual", title="Residual plot (Test)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "top1_diagnostics.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip", default="")
    args = parser.parse_args()
    for d in (OUTPUT_DIR, FIGURE_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    skip.add("ExtraTrees")

    spec, table = load_features(args.features, args.manifest)
    feature_cols = spec.all_columns()
    X = table[feature_cols]
    y = table["popularity"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"[split] train={len(X_train)} holdout={len(X_test)} | features={len(feature_cols)} cột")
    cv = KFold(n_splits=3 if args.quick else CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_iter = 3 if args.quick else N_ITER

    candidates = get_candidates(spec, X_train, y_train, args.quick, skip)
    total_models = len(candidates)
    rows, fitted = [], {}
    run_started = time.time()
    completed_model_times = []

    print(
        f"\\n[plan] {total_models} mô hình | CV={cv.get_n_splits()} folds | "
        f"N_ITER={n_iter} | n_jobs=-1",
        flush=True
    )

    for model_idx, cand in enumerate(candidates, start=1):
        planned_fits, search_desc = _planned_fits(cand, cv, n_iter)
        model_started = time.time()
        elapsed_before = time.time() - run_started
        avg_model_time = (
            sum(completed_model_times) / len(completed_model_times)
            if completed_model_times else None
        )
        eta_before = (
            avg_model_time * (total_models - model_idx + 1)
            if avg_model_time is not None else None
        )

        print(
            f"\\n{'=' * 76}\\n"
            f"[MODEL {model_idx}/{total_models}] {cand.name}\\n"
            f"   Search: {search_desc} | dự kiến {planned_fits} lần fit\\n"
            f"   Đã chạy: {_format_duration(elapsed_before)}"
            + (f" | ETA toàn bộ: khoảng {_format_duration(eta_before)}" if eta_before is not None
               else " | ETA: đang thu thập thời gian mô hình đầu tiên")
            + f"\\n{'=' * 76}",
            flush=True
        )

        try:
            est, m = evaluate_candidate(cand, X_train, y_train, cv, n_iter)
            fitted[cand.name] = est
            status = "ok"
            print(
                f"   [DONE] {cand.name} | CV R²={m['cv_r2_mean']:.4f} | "
                f"CV MAE={m['cv_mae_mean']:.4f} | "
                f"thời gian={_format_duration(m['runtime_seconds'])}",
                flush=True
            )
        except Exception as e:
            m, status = {}, f"failed: {type(e).__name__}: {str(e)[:200]}"
            print(f"   [FAILED] {status}", flush=True)

        model_elapsed = time.time() - model_started
        completed_model_times.append(model_elapsed)
        rows.append({"model": cand.name, "group": cand.group, "status": status, **m})

        # Lưu kết quả sau MỖI mô hình để không mất các mô hình đã hoàn thành.
        checkpoint = pd.DataFrame(rows)
        checkpoint.to_csv(OUTPUT_DIR / "cv_results_checkpoint.csv", index=False)
        checkpoint.to_csv(OUTPUT_DIR / "cv_results_all_models.csv", index=False)

        elapsed_total = time.time() - run_started
        avg_model_time = sum(completed_model_times) / len(completed_model_times)
        remaining_eta = avg_model_time * (total_models - model_idx)
        print(
            f"[PROGRESS] {model_idx}/{total_models} mô hình hoàn tất | "
            f"tổng thời gian={_format_duration(elapsed_total)} | "
            f"ETA còn lại ~{_format_duration(remaining_eta)}",
            flush=True
        )

    cv_table = pd.DataFrame(rows)
    ok = cv_table["status"].eq("ok") & cv_table["model"].ne("Dummy Mean")
    cv_table["meets_target"] = False
    cv_table["selection_score"] = np.nan
    cv_table.loc[ok, "meets_target"] = (cv_table.loc[ok, "cv_r2_mean"] > R2_THRESHOLD) & \
                                      (cv_table.loc[ok, "cv_mae_mean"] < MAE_THRESHOLD)
    cv_table.loc[ok, "selection_score"] = (1 - cv_table.loc[ok, "cv_r2_mean"]) + cv_table.loc[ok, "cv_mae_mean"]
    cv_table.to_csv(OUTPUT_DIR / "cv_results_all_models.csv", index=False)

    eligible = cv_table[ok].sort_values(["meets_target", "selection_score"], ascending=[False, True])
    top = eligible.head(TOP_K).reset_index(drop=True)
    n_pass = int(top["meets_target"].sum()) if len(top) else 0
    print(f"\n[select] {n_pass}/{len(top)} mô hình trong top đạt mục tiêu "
          f"(CV R² > {R2_THRESHOLD}, CV MAE < {MAE_THRESHOLD})")

    preds = []
    for rank, row in top.iterrows():
        est = fitted[row["model"]]
        p = est.predict(X_test)
        test = {"test_r2": r2_score(y_test, p), "test_mae": mean_absolute_error(y_test, p),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, p)))}
        for k, v in test.items():
            top.loc[rank, k] = v
        preds.append(pd.DataFrame({"model": row["model"], "repo_id": table.loc[y_test.index, "repo_id"].values,
                                   "full_name": table.loc[y_test.index, "full_name"].values,
                                   "actual": y_test.values, "predicted": p}))
        joblib.dump({"model": est, "model_name": row["model"], "rank": rank + 1,
                     "feature_columns": feature_cols, "target_version": TARGET_VERSION,
                     "cv_metrics": {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()},
                     "test_metrics": test},
                    MODEL_DIR / f"top{rank + 1}_{row['model'].replace(' ', '_')}.joblib")
    if len(top):
        top.insert(0, "rank", range(1, len(top) + 1))
        top.to_csv(OUTPUT_DIR / "selected_top5_models.csv", index=False)
        pd.concat(preds).to_csv(OUTPUT_DIR / "predictions_holdout_top5.csv", index=False)
        plot_top1(y_test.values, fitted[top.iloc[0]["model"]].predict(X_test), top.iloc[0]["model"])
        pd.set_option("display.width", 220)
        print(top[["rank", "model", "meets_target", "cv_r2_mean", "cv_mae_mean",
                    "overfit_gap_r2", "test_r2", "test_mae"]].to_string(index=False))
    with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump({"target_version": TARGET_VERSION, "features": args.features.name,
                   "n_rows": int(len(table)), "n_train": int(len(X_train)), "n_holdout": int(len(X_test)),
                   "target": {"cv_r2_gt": R2_THRESHOLD, "cv_mae_lt": MAE_THRESHOLD},
                   "models_meeting_target": n_pass,
                   "skipped_or_failed": cv_table.loc[~ok, ["model", "status"]].to_dict("records")},
                  f, indent=2, ensure_ascii=False, default=str)


def load_features(features_path, manifest_path):
    """Đọc bảng feature và manifest do preprocessing tạo. Kiểm tra schema trước khi huấn luyện."""
    if not features_path.exists() or not manifest_path.exists():
        raise SystemExit("Thiếu github_features.csv hoặc feature_manifest.json: "
                         "chạy preprocessing/clean_data.py trước")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    spec = FeatureSpec(**manifest["spec"])
    table = pd.read_csv(features_path, low_memory=False)
    # CSV lưu chuỗi rỗng thành ô trống, đọc lại thành NaN: khôi phục đúng kiểu cho cột chữ
    if spec.topic_col:
        table[spec.topic_col] = table[spec.topic_col].fillna("").astype(str)
    for c in spec.cat_cols:
        table[c] = table[c].fillna("Unknown").astype(str)
    if spec.lang_col:
        table[spec.lang_col] = table[spec.lang_col].map(parse_list)
    cols = spec.all_columns()
    missing = [c for c in cols + ["popularity"] if c not in table.columns]
    if missing:
        raise SystemExit(f"Bảng feature thiếu cột theo manifest: {missing}")
    leaked = FORBIDDEN_FEATURES & set(cols)
    if leaked:
        raise SystemExit(f"Manifest chứa cột bị cấm (leakage): {leaked}")
    for c in spec.numeric_cols() + spec.bin_cols + spec.bool_cols:
        table[c] = pd.to_numeric(table[c], errors="coerce")
    all_nan = [c for c in cols if table[c].isna().all()]
    if all_nan:
        raise SystemExit(f"Cột toàn NaN không được có trong manifest: {all_nan}")
    if table["popularity"].isna().any():
        raise SystemExit("popularity có giá trị thiếu")
    print(f"[load] {len(table)} repo | snapshot={manifest['snapshot_utc']} | "
          f"cột bị bỏ khi làm sạch: {[d['column'] for d in manifest['dropped_columns']]}")
    return spec, table


if __name__ == "__main__":
    main()
