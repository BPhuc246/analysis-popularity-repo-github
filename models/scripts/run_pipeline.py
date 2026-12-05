"""Chạy toàn bộ quy trình headless:
kiểm tra dữ liệu -> training + CV + GridSearch (Train) -> đánh giá Test một lần
-> chọn (phiên bản dữ liệu, mô hình) theo CV R² -> lưu model -> xuất bảng và biểu đồ.

Cách dùng (từ thư mục gốc models/):
    python scripts/run_pipeline.py                      # chạy cả 3 phiên bản
    python scripts/run_pipeline.py --versions zscore    # chỉ một phiên bản
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from src import config as C  # noqa: E402
from src import visualization as V  # noqa: E402
from src.data_validation import load_processed, load_raw, save_report, validate_processed, validate_raw  # noqa: E402
from src.evaluation import cross_validate_models, evaluate_on_test, permutation_importance_table  # noqa: E402
from src.modeling import model_specs  # noqa: E402
from src.packaging import save_bundle  # noqa: E402
from src.training import assemble_dataset, level_thresholds, split_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--versions", nargs="+", default=list(C.DATASET_FILES), choices=list(C.DATASET_FILES))
    args = parser.parse_args()

    for d in (C.OUTPUTS_DIR, C.FIGURES_DIR, C.SAVED_MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    raw_report = validate_raw(raw)
    save_report(raw_report, C.OUTPUTS_DIR / "data_validation_raw.json")
    if not raw_report["repo_id_unique"]:
        raise SystemExit("repo_id không duy nhất trong raw. Dừng để tránh join sai.")
    if raw_report["missing_expected_cols"]:
        print("CẢNH BÁO thiếu cột:", raw_report["missing_expected_cols"])

    cv = KFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)
    runs: dict = {}
    for version in args.versions:
        print(f"\n=== Phiên bản: {version} ===")
        proc = load_processed(version)
        report = validate_processed(raw, proc, version)
        save_report(report, C.OUTPUTS_DIR / f"data_validation_{version}.json")
        print(f"Phương pháp suy luận chủ đạo: {report['dominant_method']} | cột thiếu: {report['missing_values'] or 'không'}")
        if report["leakage_source_cols_present"] or report["binned_columns"]:
            print(f"  Sẽ loại khỏi X: {report['leakage_source_cols_present'] + report['binned_columns']}")

        X, y, groups, ids = assemble_dataset(raw, proc)
        tr, te = split_dataset(groups)
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te, ids_te = X.iloc[te], y.iloc[te], ids.iloc[te]
        print(f"Train: {len(tr)} dòng | Test: {len(te)} dòng | số feature: {X.shape[1]}")

        cv_results = cross_validate_models(model_specs(C.feature_columns()), X_tr, y_tr, cv)
        test_df, preds = evaluate_on_test(cv_results, X_te, y_te)
        runs[version] = {"cv": cv_results, "test": test_df, "preds": preds,
                         "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te, "ids_te": ids_te}
        for name, r in cv_results.items():
            s = r["summary"]
            print(f"  {name:<18} CV R²={s['cv_r2_mean']:.4f}±{s['cv_r2_std']:.4f}  gap={s['overfit_gap_r2']:.4f}")

    # Chọn theo CV R² (không dùng Test để chọn)
    best_version, best_name = max(
        ((v, m) for v in runs for m in runs[v]["cv"]),
        key=lambda t: runs[t[0]]["cv"][t[1]]["summary"]["cv_r2_mean"],
    )
    print(f"\nMô hình được chọn (theo CV R²): {best_name} | phiên bản: {best_version}")

    # ---- Bảng kết quả ----
    comp_rows, cv_long, grid_frames = [], [], []
    for v, run in runs.items():
        tm = run["test"].set_index("model")
        for name, r in run["cv"].items():
            s = r["summary"]
            comp_rows.append({
                "dataset": v, "model": name, "label": f"{v} | {name}",
                "best_params": str(s["best_params"]),
                "cv_r2_mean": s["cv_r2_mean"], "cv_r2_std": s["cv_r2_std"],
                "cv_mae": s["cv_mae"], "cv_rmse": s["cv_rmse"],
                "train_r2_mean": s["train_r2_mean"], "overfit_gap_r2": s["overfit_gap_r2"],
                "test_r2": tm.loc[name, "test_r2"], "test_mse": tm.loc[name, "test_mse"],
                "test_rmse": tm.loc[name, "test_rmse"], "test_mae": tm.loc[name, "test_mae"],
            })
            for k, scores in r["fold_scores"].items():
                for fold, val in enumerate(scores, start=1):
                    cv_long.append({"dataset": v, "model": name, "label": f"{v} | {name}",
                                    "fold": fold, "metric": k, "value": val})
            grid_frames.append(r["grid"].assign(dataset=v)[[
                "dataset", "model", "params", "mean_test_r2", "std_test_r2", "rank_test_r2",
                "mean_train_r2", "mean_test_mae", "mean_test_rmse"]].assign(params=lambda d: d["params"].astype(str)))

    comparison = pd.DataFrame(comp_rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    comparison.to_csv(C.OUTPUTS_DIR / "model_comparison.csv", index=False)
    cv_long_df = pd.DataFrame(cv_long)
    cv_long_df.to_csv(C.OUTPUTS_DIR / "cross_validation_results.csv", index=False)
    pd.concat(grid_frames).to_csv(C.OUTPUTS_DIR / "hyperparameter_results.csv", index=False)

    # ---- Model được chọn ----
    best_run = runs[best_version]
    best = best_run["cv"][best_name]
    est, feats = best["estimator"], best["features"]
    X_te, y_te = best_run["X_te"], best_run["y_te"]
    pred = best_run["preds"][best_name]

    test_pred = pd.DataFrame({"repo_id": best_run["ids_te"].to_numpy(), "actual": y_te.to_numpy(),
                              "predicted": pred})
    test_pred["residual"] = test_pred["actual"] - test_pred["predicted"]
    test_pred.to_csv(C.OUTPUTS_DIR / "test_predictions.csv", index=False)

    imp = permutation_importance_table(est, X_te[feats], y_te)
    imp.to_csv(C.OUTPUTS_DIR / "feature_importance.csv", index=False)

    test_row = best_run["test"].set_index("model").loc[best_name]
    test_metrics = {k: float(test_row[f"test_{k}"]) for k in ["r2", "mse", "rmse", "mae"]}
    bundle_dir = save_bundle(
        est, model_name=best_name, dataset_version=best_version, features=feats,
        thresholds=level_thresholds(best_run["y_tr"]), best_params=best["summary"]["best_params"],
        test_metrics=test_metrics,
        top_features=imp[["feature", "importance_mean"]].rename(columns={"importance_mean": "importance"})
        .to_dict("records"),
    )
    print(f"Đã lưu model vào: {bundle_dir}")

    # ---- Biểu đồ ----
    V.plot_actual_vs_predicted(y_te, pred)
    V.plot_residuals(pred, test_pred["residual"])
    V.plot_distribution(y_te, pred)
    V.plot_model_comparison(comparison)
    V.plot_cv_scores(cv_long_df[cv_long_df["metric"] == "r2"])
    V.plot_feature_importance(imp)
    print(f"Đã lưu biểu đồ vào: {C.FIGURES_DIR}")
    print("\nHoàn tất. Xem outputs/model_comparison.csv để có bảng so sánh đầy đủ.")


if __name__ == "__main__":
    main()
