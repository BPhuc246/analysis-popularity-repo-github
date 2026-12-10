"""Giai đoạn 6 - ANOVA theo Bài 05 (Deliverable D5).

Các bước: chọn biến nhóm và biến kết quả; boxplot; kiểm tra cỡ mẫu và phương sai (Levene);
One-way ANOVA cổ điển; Welch ANOVA khi phương sai không đồng nhất; Kruskal-Wallis; eta²;
hậu kiểm Tukey (phương sai đồng nhất) hoặc Games-Howell (không đồng nhất); Holm trên toàn bộ kiểm định.

Kết luận chỉ là khác biệt trung bình thống kê; không chứng minh nhân quả.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import skew  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_analysis, save_figure, save_table, save_text  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.plotting import safe_log1p  # noqa: E402
from utils.stats_tests import eta_squared, games_howell, holm, tukey_pairs, welch_anova  # noqa: E402

log = get_logger("07_anova")
OTHER = "Khác (nhóm hiếm)"
DEPENDENTS = {
    "log_stars": "log(1 + star_count)",
    "log_forks": "log(1 + forks_count)",
    "star_count": "star_count (raw, kiểm tra độ nhạy)",
}
FACTORS = {
    "language_group": "Ngôn ngữ chính",
    "license_group": "Giấy phép",
    "has_wiki": "Bật Wiki",
    "has_issues": "Bật Issues",
    "created_year": "Năm tạo (cohort)",
}


def prepare(df: pd.DataFrame, dv: str, factor: str) -> dict:
    d = df[[dv, factor]].copy()
    d[dv] = safe_log1p(d[dv]) if dv.startswith("log_") else pd.to_numeric(d[dv], errors="coerce")
    d = d.dropna()
    d[factor] = d[factor].astype(str)
    d = d[d[factor] != OTHER]
    counts = d[factor].value_counts()
    keep = counts[counts >= cfg.MIN_GROUP_SIZE].index
    d = d[d[factor].isin(keep)]
    labels = sorted(d[factor].unique())
    groups = [d.loc[d[factor] == lab, dv].to_numpy() for lab in labels]
    return {"labels": labels, "groups": groups}


def run_test(df: pd.DataFrame, dv: str, factor: str):
    p = prepare(df, dv, factor)
    labels, groups = p["labels"], p["groups"]
    if len(groups) < 2:
        log.info("Bỏ qua %s ~ %s: dưới 2 nhóm đủ mẫu", dv, factor)
        return None, None
    F_c, p_c = stats.f_oneway(*groups)
    F_w, df1, df2, p_w = welch_anova(groups)
    H, p_kw = stats.kruskal(*groups)
    lev_stat, p_lev = stats.levene(*groups, center="median")
    eta2 = eta_squared(groups)
    max_skew = max(abs(float(skew(g, bias=False))) for g in groups if len(g) > 2)
    hetero = p_lev < cfg.ALPHA
    row = {
        "dependent": dv, "factor": factor, "k_groups": len(groups), "n_total": int(sum(len(g) for g in groups)),
        "min_group_n": int(min(len(g) for g in groups)), "max_group_n": int(max(len(g) for g in groups)),
        "levene_stat": lev_stat, "levene_p": p_lev, "variance_unequal": bool(hetero),
        "F_classic": F_c, "p_classic": p_c,
        "F_welch": F_w, "df1_welch": df1, "df2_welch": df2, "p_welch": p_w,
        "H_kruskal": H, "p_kruskal": p_kw, "eta_squared": eta2,
        "max_abs_group_skew": max_skew,
        "primary_test": "Welch" if hetero else "ANOVA cổ điển",
        "p_primary": p_w if hetero else p_c,
    }
    posthoc = None
    if len(groups) > 2:
        posthoc = games_howell(groups, labels) if hetero else tukey_pairs(groups, labels)
        posthoc.insert(0, "factor", factor)
        posthoc.insert(0, "dependent", dv)
        posthoc["method"] = "Games-Howell" if hetero else "Tukey HSD"
    if len(groups) == 2:
        t, pt = stats.ttest_ind(groups[0], groups[1], equal_var=not hetero)
        row["t_test_stat"] = float(t)
        row["t_test_p"] = float(pt)
        row["note"] = "hai nhóm: ANOVA cổ điển tương đương t-test (p giống hệt khi phương sai bằng nhau)"
    row["groups_used"] = " | ".join(f"{l} (n={len(g):,})" for l, g in zip(labels, groups))
    return row, posthoc


def boxplot(df: pd.DataFrame, factor: str, filename: str, top: int = 8) -> None:
    p = prepare(df, "log_stars", factor)
    labels, groups = p["labels"], p["groups"]
    order = np.argsort([-np.median(g) for g in groups])[:top]
    labels = [labels[i] for i in order]
    groups = [groups[i] for i in order]
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(groups)), 5.5))
    ax.boxplot(groups, showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1), [f"{l}\n(n={len(g):,})" for l, g in zip(labels, groups)],
                  rotation=35, ha="right", fontsize=8)
    ax.set(title=f"log(1 + stars) theo {FACTORS[factor].lower()} (nhóm n ≥ {cfg.MIN_GROUP_SIZE}, sắp theo median)",
           ylabel="log(1 + star_count)")
    save_figure(fig, filename)


def main() -> None:
    df = read_analysis()
    rows, posthoc = [], []
    for dv in DEPENDENTS:
        for f in FACTORS:
            row, ph = run_test(df, dv, f)
            if row is None:
                continue
            rows.append(row)
            if ph is not None and not ph.empty:
                posthoc.append(ph)
    res = pd.DataFrame(rows)
    if res.empty:
        log.warning("Không có kiểm định nào được thực hiện.")
        return
    res["p_primary_holm"] = holm(res["p_primary"].to_numpy())
    res["significant_after_holm"] = res["p_primary_holm"] < cfg.ALPHA
    save_table(res, "anova_results.csv")
    ph_df = pd.concat(posthoc, ignore_index=True) if posthoc else pd.DataFrame()
    if not ph_df.empty:
        save_table(ph_df, "anova_posthoc.csv")

    for _, r in res.iterrows():
        log.info("%s ~ %s | k=%d n=%d | Levene p=%.2g | %s F=%.2f p=%.2g | Welch p=%.2g | η²=%.4f | p_Holm=%.2g → %s",
                 r["dependent"], r["factor"], r["k_groups"], r["n_total"], r["levene_p"], r["primary_test"],
                 r["F_classic"] if r["primary_test"] == "ANOVA cổ điển" else r["F_welch"], r["p_primary"],
                 r["p_welch"], r["eta_squared"], r["p_primary_holm"],
                 "có khác biệt (sau Holm)" if r["significant_after_holm"] else "chưa đủ bằng chứng")

    boxplot(df, "language_group", "07_box_log_stars_by_language.png")
    boxplot(df, "license_group", "07_box_log_stars_by_license.png")
    boxplot(df, "has_wiki", "07_box_log_stars_by_wiki.png")
    boxplot(df, "created_year", "07_box_log_stars_by_cohort.png", top=12)

    lines = [
        "# Báo cáo ANOVA (tự sinh từ kết quả tính toán)",
        "",
        f"H0: trung bình của biến kết quả bằng nhau giữa các nhóm. Alpha = {cfg.ALPHA}; nhóm n ≥ {cfg.MIN_GROUP_SIZE}.",
        "Mức ý nghĩa được hiệu chỉnh Holm trên toàn bộ kiểm định. Kết quả không chứng minh nhân quả.",
        "",
        "| Biến kết quả | Nhóm | k | n | Levene p | Kiểm định chính | F | p | p (Holm) | η² | Kết luận |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in res.iterrows():
        F = r["F_classic"] if r["primary_test"] == "ANOVA cổ điển" else r["F_welch"]
        lines.append(f"| {r['dependent']} | {r['factor']} | {r['k_groups']} | {r['n_total']:,} | {r['levene_p']:.2g} | "
                     f"{r['primary_test']} | {F:.2f} | {r['p_primary']:.2g} | {r['p_primary_holm']:.2g} | "
                     f"{r['eta_squared']:.4f} | {'khác biệt sau Holm' if r['significant_after_holm'] else 'chưa đủ bằng chứng'} |")
    lines += ["", "## Ghi chú giả định", "",
              "- Stars và forks lệch phải mạnh; kiểm định trên log1p là chính, raw là kiểm tra độ nhạy.",
              "- Levene (center=median) quyết định dùng ANOVA cổ điển hay Welch; hậu kiểm tương ứng.",
              "- Kết quả hai nhóm (Wiki, Issues) tương đương t-test; p-value được ghi cùng bảng.",
              "- Khác biệt thống kê không cho biết khác biệt thực tế lớn đến đâu; xem eta² và median."]
    save_text("\n".join(lines) + "\n", "anova_report.md")
    log.info("Hoàn tất 07_anova")


if __name__ == "__main__":
    main()
