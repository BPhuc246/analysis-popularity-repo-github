"""Giai đoạn 5 – Gom nhóm: groupby, pivot, value_counts; phần mở rộng K-Means (Deliverable D4, D6).

Groupby là gom các dòng theo danh mục có sẵn. K-Means là phân cụm không giám sát, chỉ là phần mở rộng.
K-Means không dùng stars/forks và không dùng ID để cụm đặc trưng repo độc lập với popularity.
Tên cụm không được đặt trước khi xem hồ sơ cụm.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

import config as cfg  # noqa: E402
from utils.clustering import build_matrix, evaluate_k, scale  # noqa: E402
from utils.data_io import read_analysis, save_figure, save_table  # noqa: E402
from utils.logger import get_logger  # noqa: E402

log = get_logger("06_group_analysis")
OTHER = "Khác (nhóm hiếm)"
FACTORS = ["language_group", "license_group", "default_branch", "has_issues", "has_wiki", "has_readme", "created_year"]


def groupby_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in FACTORS:
        d = df.dropna(subset=[f])
        g = d.groupby(f)
        out = pd.DataFrame({
            "repo_count": g["repo_id"].nunique(),
            "median_stars": g["star_count"].median(),
            "mean_stars": g["star_count"].mean(),
            "q1_stars": g["star_count"].quantile(0.25),
            "q3_stars": g["star_count"].quantile(0.75),
            "median_forks": g["forks_count"].median(),
            "mean_forks": g["forks_count"].mean(),
        }).reset_index().rename(columns={f: "level"})
        out.insert(0, "factor", f)
        out["iqr_stars"] = out["q3_stars"] - out["q1_stars"]
        out["meets_min_n"] = out["repo_count"] >= cfg.MIN_GROUP_SIZE
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def pivots(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["has_wiki", "has_issues"]).copy()
    d["has_wiki"] = d["has_wiki"].astype(bool).map({True: "Có Wiki", False: "Không Wiki"})
    d["has_issues"] = d["has_issues"].astype(bool).map({True: "Có Issues", False: "Không Issues"})
    top = df["language_group"].value_counts().drop(OTHER, errors="ignore").head(cfg.TOP_N).index
    d = d[d["language_group"].isin(top)]
    out = {
        "language_x_wiki_repo_count": pd.pivot_table(d, index="language_group", columns="has_wiki",
                                                     values="repo_id", aggfunc="nunique", fill_value=0),
        "language_x_issues_repo_count": pd.pivot_table(d, index="language_group", columns="has_issues",
                                                       values="repo_id", aggfunc="nunique", fill_value=0),
        "language_x_wiki_median_stars": pd.pivot_table(d, index="language_group", columns="has_wiki",
                                                       values="star_count", aggfunc="median"),
    }
    lic = df["license_group"].value_counts().drop(OTHER, errors="ignore").head(cfg.TOP_N).index
    dl = df[df["license_group"].isin(lic)].dropna(subset=["has_wiki"]).copy()
    dl["has_wiki"] = dl["has_wiki"].astype(bool).map({True: "Có Wiki", False: "Không Wiki"})
    out["license_x_wiki_repo_count"] = pd.pivot_table(dl, index="license_group", columns="has_wiki",
                                                      values="repo_id", aggfunc="nunique", fill_value=0)
    return out


def plot_pivot_heatmap(piv: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(np.log1p(piv.values.astype(float)), cmap="Blues", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, "" if np.isnan(v) else f"{v:,.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="log(1 + median stars)")
    ax.set_title("Median stars theo ngôn ngữ và tình trạng Wiki (ô ghi giá trị gốc)")
    save_figure(fig, "06_pivot_language_wiki_median_stars.png")


def kmeans_extension(df: pd.DataFrame) -> None:
    feats = cfg.CLUSTER_FEATURES
    base = df.dropna(subset=feats).reset_index(drop=True)
    X = build_matrix(base, feats)
    Xs = scale(X)
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    idx = rng.choice(len(Xs), size=min(cfg.SAMPLE_N, len(Xs)), replace=False)
    log.info("K-Means trên %d repo, đặc trưng: %s", len(base), feats)

    ksel = evaluate_k(Xs, cfg.CLUSTER_K_RANGE, idx, cfg.RANDOM_STATE)
    save_table(ksel, "cluster_k_selection.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ksel["k"], ksel["inertia"], marker="o", label="Inertia (elbow)")
    ax.set(xlabel="Số cụm k", ylabel="Inertia")
    ax2 = ax.twinx()
    ax2.plot(ksel["k"], ksel["silhouette_sample"], marker="s", color="tab:orange", label="Silhouette (mẫu)")
    ax2.set_ylabel("Silhouette")
    ax.set_title("Chọn số cụm: inertia và silhouette (tham khảo cả hai)")
    save_figure(fig, "06_kmeans_k_selection.png")

    best_k = int(ksel.loc[ksel["silhouette_sample"].idxmax(), "k"])
    log.info("k có silhouette cao nhất trong %s: %d; luôn đối chiếu với elbow.", list(cfg.CLUSTER_K_RANGE), best_k)
    km = KMeans(n_clusters=best_k, random_state=cfg.RANDOM_STATE, n_init=10)
    labels = km.fit_predict(Xs)
    stab = []
    for seed in (1, 7, 13):
        alt = KMeans(n_clusters=best_k, random_state=seed, n_init=10).fit_predict(Xs[idx])
        stab.append(adjusted_rand_score(labels[idx], alt))
    save_table(pd.DataFrame({"comparison": ["seed 1", "seed 7", "seed 13"], "ARI": stab}), "cluster_stability_ari.csv")
    log.info("ARI ổn định (so với seed khác, trên mẫu): %s", [round(s, 3) for s in stab])
    log.info("Silhouette (toàn bộ mẫu chọn): %.3f", silhouette_score(Xs[idx], labels[idx]))

    save_table(pd.DataFrame({"repo_id": base[cfg.ID_COL].values, "cluster_id": labels}), "cluster_labels.csv")
    tmp = base.assign(cluster_id=labels)
    rows = []
    for cid, g in tmp.groupby("cluster_id"):
        top_lang = g["language_group"].value_counts(normalize=True)
        rows.append({
            "cluster_id": cid, "repo_count": len(g), "share_pct": round(100 * len(g) / len(tmp), 3),
            **{f"median_{f}": g[f].median() for f in feats},
            "median_stars_(không dùng để cụm)": g["star_count"].median(),
            "median_forks_(không dùng để cụm)": g["forks_count"].median(),
            "share_has_wiki_pct": round(100 * g["has_wiki"].astype(float).mean(), 2),
            "share_has_issues_pct": round(100 * g["has_issues"].astype(float).mean(), 2),
            "top_language_group": top_lang.index[0], "top_language_share_pct": round(100 * top_lang.iloc[0], 2),
        })
    save_table(pd.DataFrame(rows), "cluster_profile.csv")

    pca = PCA(n_components=2, random_state=cfg.RANDOM_STATE)
    Z = pca.fit_transform(Xs[idx])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels[idx], cmap="tab10", s=8, alpha=0.5)
    handles, _ = sc.legend_elements()
    ax.legend(handles, [f"Cụm {i}" for i in range(best_k)], title="Cụm", fontsize=8)
    ax.set(title=f"Các cụm repo (k = {best_k}), PCA 2 thành phần để hiển thị",
           xlabel=f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% phương sai)",
           ylabel=f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% phương sai)")
    save_figure(fig, "06_kmeans_pca_clusters.png")


def main() -> None:
    df = read_analysis()
    log.info("Số repo: %d", len(df))
    save_table(groupby_summary(df), "groupby_summary.csv")
    pivot_tables = pivots(df)
    for name, piv in pivot_tables.items():
        save_table(piv, f"pivot_{name}.csv", index=True)
        log.info("Pivot %s:\n%s", name, piv.to_string())
    plot_pivot_heatmap(pivot_tables["language_x_wiki_median_stars"])
    kmeans_extension(df)
    log.info("Hoàn tất 06_group_analysis")


if __name__ == "__main__":
    main()
