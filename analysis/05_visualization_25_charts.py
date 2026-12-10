"""Giai đoạn 4 - 25 biểu đồ Matplotlib theo 5 nhóm × 5 dạng (Deliverable D3, D9).

Mỗi biểu đồ là một hàm riêng (c01..c25) nhận (df, ax) hoặc (df, fig) và trả về danh sách nhận xét
TÍNH TỪ DỮ LIỆU đang vẽ. Dashboard (08) dùng lại các hàm này với bộ lọc.

Đầu ra:
- outputs/figures/NN_<tên>.png (200 dpi)
- outputs/reports/chart_notes.md: câu hỏi, dữ liệu, lý do chọn, cách đọc, nhận xét, giới hạn, syntax
- outputs/tables/chart_catalog.csv

Quy trình 5 bước (Bài 04): câu hỏi → hiểu dữ liệu → thông điệp → chọn họa đồ → hiệu chỉnh (tiêu đề,
trục có đơn vị, n, chú thích, sắp xếp). Tiêu đề là câu hỏi để không khẳng định vượt quá dữ liệu.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402
from scipy.stats import gaussian_kde, spearmanr  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_analysis, save_figure, save_table, save_text  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.plotting import annotate_n, safe_log1p, sample, top_levels  # noqa: E402
from utils.stats_tests import iqr_bounds  # noqa: E402

log = get_logger("05_visualization_25_charts")
OTHER = "Khác (nhóm hiếm)"
NUMERIC = cfg.ANALYSIS_NUMERIC


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def _empty(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    return [msg]


def _langs(df, n=cfg.TOP_N):
    return top_levels(df["language_group"], n, cfg.MIN_GROUP_SIZE, exclude=[OTHER])


# ================= Nhóm 1: Độ phân bố - độ trải =================
def c01_histogram(df, ax):
    s = _num(df, "star_count").dropna()
    if s.empty:
        return _empty(ax, "Không có dữ liệu stars")
    p99, med = s.quantile(0.99), s.median()
    ax.hist(s.clip(upper=p99), bins=50, edgecolor="white")
    ax.axvline(med, color="red", ls="--", label=f"Median = {med:,.0f}")
    ax.legend(loc="upper right")
    ax.set(title="Stars tập trung ở khoảng nào?",
           xlabel=f"Số stars (raw; giá trị > P99 = {p99:,.0f} được gộp vào cột cuối)",
           ylabel="Số repository")
    annotate_n(ax, len(s))
    return [f"Median = {med:,.0f} stars; mean = {s.mean():,.1f} stars.",
            f"{100 * (s > p99).mean():.1f}% repo vượt P99 ({p99:,.0f} stars)."]


def c02_kde(df, ax):
    x = safe_log1p(_num(df, "star_count")).dropna()
    if x.empty:
        return _empty(ax, "Không có dữ liệu stars")
    xs = sample(x.to_frame("x"), cfg.SAMPLE_N, cfg.RANDOM_STATE)["x"]
    xs.plot.kde(ax=ax)
    grid = np.linspace(x.min(), x.max(), 400)
    y = gaussian_kde(xs.to_numpy())(grid)
    peaks, _ = find_peaks(y, prominence=0.02 * y.max())
    ax.set(title="Phân phối log(1 + stars) có mấy đỉnh?", xlabel="log(1 + star_count)", ylabel="Mật độ")
    annotate_n(ax, len(x))
    where = ", ".join(f"{grid[p]:.2f}" for p in peaks) or "không có"
    return [f"Số đỉnh rõ trên mẫu {len(xs):,} điểm: {len(peaks)} (tại log1p ≈ {where})."]


def c03_boxplot(df, ax):
    x = safe_log1p(_num(df, "star_count")).dropna()
    if x.empty:
        return _empty(ax, "Không có dữ liệu stars")
    ax.boxplot(x, vert=False)
    ax.set_yticks([])
    ax.set(title="Median, IQR và ngoại lệ của stars?", xlabel="log(1 + star_count)")
    annotate_n(ax, len(x))
    lo, hi = iqr_bounds(x)
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    return [f"Median ≈ {np.expm1(med):,.0f} stars; IQR (log) từ {np.expm1(q1):,.0f} đến {np.expm1(q3):,.0f} stars.",
            f"{100 * ((x < lo) | (x > hi)).mean():.1f}% điểm nằm ngoài hàng rào IQR (chỉ để kiểm tra, không loại bỏ)."]


def c04_violin(df, ax):
    langs = _langs(df, cfg.TOP_N)
    if len(langs) < 2:
        return _empty(ax, f"Không đủ ngôn ngữ có n ≥ {cfg.MIN_GROUP_SIZE}")
    data = [safe_log1p(df.loc[df["language_group"] == l, "star_count"]).dropna().to_numpy() for l in langs]
    ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, len(langs) + 1), [f"{l}\n(n={len(d):,})" for l, d in zip(langs, data)],
                  rotation=35, ha="right", fontsize=8)
    ax.set(title="Hình dạng phân phối stars có khác giữa các ngôn ngữ?", ylabel="log(1 + star_count)")
    meds = {l: np.median(d) for l, d in zip(langs, data)}
    hi_l = max(meds, key=meds.get)
    lo_l = min(meds, key=meds.get)
    return [f"Median log1p cao nhất: {hi_l} ({meds[hi_l]:.2f}); thấp nhất: {lo_l} ({meds[lo_l]:.2f}).",
            f"Chỉ tính các ngôn ngữ có n ≥ {cfg.MIN_GROUP_SIZE}."]


def c05_ecdf(df, ax):
    s = _num(df, "star_count").dropna().sort_values().to_numpy()
    f = _num(df, "forks_count").dropna().sort_values().to_numpy()
    if s.size == 0:
        return _empty(ax, "Không có dữ liệu")
    ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", label="stars")
    ax.step(f, np.arange(1, len(f) + 1) / len(f), where="post", label="forks")
    ax.set_xscale("symlog", linthresh=1)
    ax.set(title="Bao nhiêu % repo có số sao/fork không vượt một ngưỡng?",
           xlabel="Số stars / forks (thang symlog)", ylabel="Tỷ lệ tích lũy")
    ax.legend()
    return [f"{100 * (s <= 10).mean():.1f}% repo có ≤ 10 stars; {100 * (s <= 100).mean():.1f}% có ≤ 100 stars; "
            f"{100 * (s <= 1000).mean():.1f}% có ≤ 1 000 stars.",
            f"{100 * (f <= 10).mean():.1f}% repo có ≤ 10 forks."]


# ================= Nhóm 2: Tương quan =================
def c06_scatter(df, ax):
    d = pd.DataFrame({"size": _num(df, "size_kb"), "stars": _num(df, "star_count")}).dropna()
    d = d[(d["size"] >= 0) & (d["stars"] >= 0)]
    if d.empty:
        return _empty(ax, "Không có dữ liệu")
    s = sample(d, cfg.SAMPLE_N, cfg.RANDOM_STATE)
    ax.scatter(np.log1p(s["size"]), np.log1p(s["stars"]), alpha=0.25, s=12)
    ax.set(title="Kích thước repo và stars có đi cùng nhau không?",
           xlabel="log(1 + size_kb)", ylabel="log(1 + star_count)")
    annotate_n(ax, len(d))
    rho, _ = spearmanr(d["size"], d["stars"])
    return [f"Spearman ρ (size_kb, stars) trên toàn bộ {len(d):,} repo = {rho:.3f}.",
            "Điểm được lấy mẫu ngẫu nhiên để vẽ; hệ số tính trên toàn bộ dữ liệu."]


def c07_heatmap(df, ax):
    m = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    m = m.loc[:, m.nunique(dropna=True) > 1]
    corr = m.corr(method="spearman")
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.figure.colorbar(im, ax=ax, label="Spearman ρ")
    ax.set_title("Biến số nào liên hệ với nhau?")
    row = corr["star_count"].drop("star_count", errors="ignore").abs()
    best = row.idxmax() if not row.empty else None
    return [f"Tương quan mạnh nhất với stars (|ρ|): {best} (ρ = {corr.loc['star_count', best]:.2f})."
            if best else "Không đủ biến để so sánh với stars."]


def c08_hexbin(df, ax):
    d = pd.DataFrame({"size": _num(df, "size_kb"), "stars": _num(df, "star_count")}).dropna()
    d = d[(d["size"] >= 0) & (d["stars"] >= 0)]
    if d.empty:
        return _empty(ax, "Không có dữ liệu")
    hb = ax.hexbin(np.log1p(d["size"]), np.log1p(d["stars"]), gridsize=35, mincnt=1, bins="log", cmap="viridis")
    ax.figure.colorbar(hb, ax=ax, label="log(số repo mỗi ô)")
    ax.set(title="Mật độ repo theo kích thước và stars nằm ở đâu?",
           xlabel="log(1 + size_kb)", ylabel="log(1 + star_count)")
    rho, _ = spearmanr(d["size"], d["stars"])
    return [f"Spearman ρ = {rho:.3f} trên {len(d):,} repo; {len(hb.get_array())} ô có ít nhất 1 repo.",
            "Trục log1p được dùng để nhìn rõ vùng mật độ cao; giá trị gốc không đổi."]


def c09_hist2d(df, ax):
    d = pd.DataFrame({"stars": _num(df, "star_count"), "forks": _num(df, "forks_count")}).dropna()
    d = d[(d >= 0).all(axis=1)]
    if d.empty:
        return _empty(ax, "Không có dữ liệu")
    x, y = np.log1p(d["stars"]), np.log1p(d["forks"])
    h = ax.hist2d(x, y, bins=35, cmin=1)
    ax.figure.colorbar(h[3], ax=ax, label="Số repo")
    ax.set(title="Stars và forks cùng tập trung ở vùng nào?", xlabel="log(1 + stars)", ylabel="log(1 + forks)")
    rho, _ = spearmanr(d["stars"], d["forks"])
    return [f"Spearman ρ (stars, forks) = {rho:.3f} trên {len(d):,} repo.",
            "Ô sáng nhất là vùng có nhiều repo nhất."]


def c10_joint(df, fig):
    d = pd.DataFrame({"stars": _num(df, "star_count"), "forks": _num(df, "forks_count")}).dropna()
    d = d[(d >= 0).all(axis=1)]
    if d.empty:
        return ["Không có dữ liệu"]
    x, y = np.log1p(d["stars"]), np.log1p(d["forks"])
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4), hspace=0.05, wspace=0.05)
    a = fig.add_subplot(gs[1, 0])
    top = fig.add_subplot(gs[0, 0], sharex=a)
    right = fig.add_subplot(gs[1, 1], sharey=a)
    a.scatter(x, y, alpha=0.2, s=8)
    top.hist(x, bins=35)
    right.hist(y, bins=35, orientation="horizontal")
    top.tick_params(labelbottom=False)
    right.tick_params(labelleft=False)
    a.set(xlabel="log(1 + stars)", ylabel="log(1 + forks)")
    top.set_title("Stars-forks: quan hệ (giữa) và phân phối biên (trên, phải)")
    rho, _ = spearmanr(d["stars"], d["forks"])
    return [f"Spearman ρ = {rho:.3f}; biên trên cho thấy stars lệch phải, biên phải cho forks."]


# ================= Nhóm 3: So sánh =================
def c11_bar_language(df, ax):
    vc = df["language_group"].value_counts().drop(OTHER, errors="ignore").head(10).sort_values()
    if vc.empty:
        return _empty(ax, "Không có dữ liệu")
    ax.barh(vc.index, vc.values)
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    ax.set(title="Ngôn ngữ nào có nhiều repo nhất?", xlabel="Số repository")
    total = len(df)
    top = df["language_group"].value_counts()
    top_name = top.drop(OTHER, errors="ignore").index[0]
    return [f"Ngôn ngữ đứng đầu: {top_name} ({top[top_name]:,} repo, {100 * top[top_name] / total:.1f}% tổng).",
            f"Top 10 chiếm {100 * vc.sum() / total:.1f}% tổng repo."]


def c12_grouped_bar(df, ax):
    langs = _langs(df, cfg.TOP_N)
    if not langs:
        return _empty(ax, "Không đủ nhóm")
    g = df[df["language_group"].isin(langs)].groupby("language_group").agg(
        stars=("star_count", "median"), forks=("forks_count", "median")).loc[langs]
    x = np.arange(len(g))
    w = 0.38
    ax.bar(x - w / 2, g["stars"], w, label="Median stars")
    ax.bar(x + w / 2, g["forks"], w, label="Median forks")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(x, g.index, rotation=35, ha="right")
    ax.set(title="Median stars và forks khác nhau thế nào theo ngôn ngữ?", ylabel="Median (thang symlog)")
    ax.legend()
    best = g["stars"].idxmax()
    return [f"Median stars cao nhất: {best} ({g.loc[best, 'stars']:,.0f}); median forks của nhóm đó: {g.loc[best, 'forks']:,.0f}.",
            "Thang symlog vì median có thể bằng 0 và hai chỉ số khác độ lớn."]


def c13_boxplot_group(df, ax):
    langs = _langs(df, 6)
    if len(langs) < 2:
        return _empty(ax, f"Không đủ ngôn ngữ có n ≥ {cfg.MIN_GROUP_SIZE}")
    data = [safe_log1p(df.loc[df["language_group"] == l, "star_count"]).dropna().to_numpy() for l in langs]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(langs) + 1), [f"{l}\n(n={len(d):,})" for l, d in zip(langs, data)],
                  rotation=30, ha="right", fontsize=8)
    ax.set(title="Stars theo top ngôn ngữ: median và IQR khác nhau thế nào?", ylabel="log(1 + star_count)")
    meds = {l: np.median(d) for l, d in zip(langs, data)}
    hi_l = max(meds, key=meds.get)
    return [f"Median log1p cao nhất: {hi_l} ({meds[hi_l]:.2f}) với n = {len(data[langs.index(hi_l)]):,}.",
            "Ẩn ngoại lệ (showfliers=False) để so sánh thân phân phối."]


def c14_lollipop(df, ax):
    top = df[["full_name", "star_count"]].dropna().nlargest(10, "star_count").sort_values("star_count")
    if top.empty:
        return _empty(ax, "Không có dữ liệu")
    ax.hlines(top["full_name"], 0, top["star_count"], color="grey")
    ax.plot(top["star_count"], top["full_name"], "o", color="tab:blue")
    ax.set(title="10 repo có nhiều stars nhất", xlabel="Số stars (raw)")
    ax.tick_params(axis="y", labelsize=8)
    total = df["star_count"].sum()
    top_name = top.iloc[-1]
    return [f"Repo đứng đầu: {top_name['full_name']} ({top_name['star_count']:,.0f} stars).",
            f"10 repo này chiếm {100 * top['star_count'].sum() / total:.1f}% tổng stars của tập."]


def c15_pointrange(df, ax):
    langs = _langs(df, cfg.TOP_N)
    if not langs:
        return _empty(ax, "Không đủ nhóm")
    rows = []
    for l in langs:
        x = safe_log1p(df.loc[df["language_group"] == l, "star_count"]).dropna()
        q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
        rows.append((l, med, q1, q3, len(x)))
    g = pd.DataFrame(rows, columns=["lang", "med", "q1", "q3", "n"]).sort_values("med")
    y = np.arange(len(g))
    ax.errorbar(g["med"], y, xerr=[g["med"] - g["q1"], g["q3"] - g["med"]], fmt="o", capsize=3)
    ax.set_yticks(y, [f"{l} (n={n:,})" for l, n in zip(g["lang"], g["n"])], fontsize=8)
    ax.set(title="Median và khoảng Q1-Q3 của stars theo ngôn ngữ", xlabel="log(1 + star_count)")
    g["iqr"] = g["q3"] - g["q1"]
    widest = g.loc[g["iqr"].idxmax()]
    return [f"Median log1p cao nhất: {g.iloc[-1]['lang']} ({g.iloc[-1]['med']:.2f}).",
            f"IQR rộng nhất: {widest['lang']} ({widest['iqr']:.2f} đơn vị log)."]


# ================= Nhóm 4: So sánh với tổng thể =================
def c16_pie(df, ax):
    vc = df["language_group"].value_counts()
    top5 = vc.drop(OTHER, errors="ignore").head(5)
    other = vc.sum() - top5.sum()
    vals = list(top5.values) + ([other] if other > 0 else [])
    labs = list(top5.index) + (["Khác"] if other > 0 else [])
    if not vals:
        return _empty(ax, "Không có dữ liệu")
    ax.pie(vals, labels=labs, autopct="%1.1f%%", startangle=90, wedgeprops=dict(width=0.45),
           pctdistance=0.78, textprops=dict(fontsize=8))
    ax.set_title("Tỷ trọng ngôn ngữ chính trong toàn bộ tập (top 5 + Khác)")
    ax.axis("equal")
    return [f"Nhóm lớn nhất: {labs[0]} ({100 * vals[0] / sum(vals):.1f}%).",
            f"Nhóm 'Khác' gồm {len(vc) - len(top5) - (1 if OTHER in vc.index else 0)} ngôn ngữ còn lại và nhóm hiếm."]


def c17_waffle(df, ax):
    w = df["has_wiki"].dropna().astype(bool)
    if w.empty:
        return _empty(ax, "Không có dữ liệu")
    k = int(round(100 * w.mean()))
    colors = {"yes": "tab:green", "no": "lightgrey"}
    for i in range(100):
        r, c = divmod(i, 10)
        ax.add_patch(Rectangle((c, 9 - r), 0.9, 0.9, color=colors["yes"] if i < k else colors["no"]))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Tỷ lệ repo bật Wiki (mỗi ô ≈ 1%)")
    handles = [Rectangle((0, 0), 1, 1, color=colors["yes"]), Rectangle((0, 0), 1, 1, color=colors["no"])]
    ax.legend(handles, [f"Có Wiki: {k}%", f"Không Wiki: {100 - k}%"], loc="upper center",
              bbox_to_anchor=(0.5, -0.02), frameon=False, ncol=2)
    return [f"{100 * w.mean():.1f}% repo bật Wiki (n = {len(w):,}); làm tròn thành {k} ô."]


def c18_stacked100(df, ax):
    langs = _langs(df, cfg.TOP_N)
    if not langs:
        return _empty(ax, "Không đủ nhóm")
    sub = df[df["language_group"].isin(langs) & df["has_wiki"].notna()]
    tab = pd.crosstab(sub["language_group"], sub["has_wiki"].astype(bool), normalize="index").reindex(langs) * 100
    bottom = np.zeros(len(tab))
    for col, lab in [(False, "Không Wiki"), (True, "Có Wiki")]:
        if col in tab.columns:
            ax.bar(tab.index, tab[col], bottom=bottom, label=lab)
            bottom += tab[col].to_numpy()
    ax.set_xticks(range(len(tab)), tab.index, rotation=35, ha="right")
    ax.set(title="Tỷ lệ bật Wiki trong từng ngôn ngữ (tổng mỗi cột = 100%)", ylabel="% trong nhóm ngôn ngữ")
    ax.legend()
    if True in tab.columns:
        best = tab[True].idxmax()
        return [f"Tỷ lệ có Wiki cao nhất: {best} ({tab.loc[best, True]:.1f}%)."]
    return ["Không có dữ liệu Wiki."]


def c19_pareto(df, ax):
    vc = df["language_group"].value_counts()
    total = vc.sum()
    head = vc.head(12)
    cum = head.cumsum() / total * 100
    ax.bar(head.index, head.values)
    ax.tick_params(axis="x", rotation=45)
    ax.set_xticks(range(len(head)), head.index, rotation=45, ha="right", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(range(len(head)), cum.values, marker="o", color="tab:red")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("% tích lũy")
    ax.set(title="Vài ngôn ngữ chiếm bao nhiêu phần trăm tổng repo? (Pareto)", ylabel="Số repository")
    k80 = int((vc.cumsum() / total * 100 < 80).sum()) + 1
    return [f"{int(head.index.size)} nhóm đầu chiếm {cum.iloc[-1]:.1f}% tổng.",
            f"Cần {k80} nhóm (kể cả nhóm 'Khác') để đạt 80% tổng repo."]


def c20_reference_line(df, ax):
    langs = _langs(df, 10)
    if not langs:
        return _empty(ax, "Không đủ nhóm")
    med = df[df["language_group"].isin(langs)].groupby("language_group")["star_count"].median().loc[langs]
    base = df["star_count"].median()
    med = med.sort_values()
    ax.barh(med.index, med.values)
    ax.axvline(base, ls="--", color="red", label=f"Median toàn bộ = {base:,.0f}")
    ax.legend(loc="lower right")
    ax.set(title="Median stars của từng ngôn ngữ so với median toàn bộ?", xlabel="Median stars (raw)")
    above = int((med > base).sum())
    return [f"{above}/{len(med)} ngôn ngữ có median cao hơn median toàn bộ ({base:,.0f} stars).",
            f"Cao nhất: {med.index[-1]} ({med.iloc[-1]:,.0f} stars)."]


# ================= Nhóm 5: Tiến triển (cohort theo năm tạo - snapshot) =================
def c21_line_year(df, ax):
    y = df["created_year"].dropna().astype(int).value_counts().sort_index()
    if y.empty:
        return _empty(ax, "Không có created_at hợp lệ")
    ax.plot(y.index, y.values, marker="o")
    ax.set(title="Số repo được tạo mỗi năm thay đổi thế nào?", xlabel="Năm tạo repo (created_at)",
           ylabel="Số repository")
    peak = y.idxmax()
    return [f"Năm có nhiều repo nhất trong dữ liệu: {peak} ({y[peak]:,} repo).",
            f"Năm cuối ({y.index[-1]}) có {y.iloc[-1]:,} repo; năm cuối có thể chưa đủ dữ liệu."]


def c22_area_year(df, ax):
    langs = _langs(df, 5)
    if not langs:
        return _empty(ax, "Không đủ nhóm")
    d = df.dropna(subset=["created_year"])
    d = d[d["language_group"].isin(langs)]
    tab = pd.crosstab(d["created_year"].astype(int), d["language_group"]).reindex(columns=langs, fill_value=0)
    ax.stackplot(tab.index, tab.T.values, labels=langs, alpha=0.85)
    ax.set(title="Cơ cấu 5 ngôn ngữ chính theo năm tạo repo (số lượng)", xlabel="Năm tạo", ylabel="Số repository")
    ax.legend(loc="upper left", fontsize=8)
    share = tab.sum() / tab.values.sum() * 100
    return [f"Ngôn ngữ chiếm tỷ trọng lớn nhất trong 5 nhóm: {share.idxmax()} ({share.max():.1f}% số repo của 5 nhóm)."]


def c23_step_year(df, ax):
    y = df["created_year"].dropna().astype(int).value_counts().sort_index()
    if y.empty:
        return _empty(ax, "Không có created_at hợp lệ")
    share = y.cumsum() / y.sum()
    ax.step(share.index, share.values, where="post")
    ax.set(title="Tỷ lệ repo tích lũy đến mỗi năm tạo", xlabel="Năm tạo", ylabel="Tỷ lệ tích lũy")
    ax.set_ylim(0, 1.05)
    half = int(share[share >= 0.5].index[0])
    return [f"Đến năm {half}, tỷ lệ tích lũy đạt ≥ 50% tổng repo.",
            "Đây là thứ tự năm tạo của repo còn tồn tại trong snapshot, không phải tăng trưởng stars."]


def c24_stacked_cohort(df, ax):
    langs = _langs(df, 5)
    if not langs:
        return _empty(ax, "Không đủ nhóm")
    d = df.dropna(subset=["created_year"])
    d = d[d["language_group"].isin(langs)]
    tab = pd.crosstab(d["created_year"].astype(int), d["language_group"]).reindex(columns=langs, fill_value=0)
    bottom = np.zeros(len(tab))
    for l in langs:
        ax.bar(tab.index, tab[l], bottom=bottom, label=l)
        bottom += tab[l].to_numpy()
    ax.set(title="Cơ cấu ngôn ngữ trong từng cohort năm tạo (số lượng)", xlabel="Năm tạo", ylabel="Số repository")
    ax.legend(fontsize=8)
    biggest = int(bottom.argmax())
    return [f"Cohort lớn nhất: năm {tab.index[biggest]} ({int(bottom[biggest]):,} repo trong 5 nhóm).",
            "Dùng số lượng tuyệt đối; để so tỷ trọng, chuẩn hóa theo cột."]


def c25_heatmap_month_year(df, ax):
    d = df.dropna(subset=["created_year", "created_month"])
    if d.empty:
        return _empty(ax, "Không có created_at hợp lệ")
    tab = pd.crosstab(d["created_year"].astype(int), d["created_month"].astype(int))
    tab = tab.reindex(columns=range(1, 13), fill_value=0)
    im = ax.imshow(tab.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(12), range(1, 13))
    ax.set_yticks(range(len(tab)), tab.index, fontsize=7)
    ax.set(title="Repo được tạo nhiều vào tháng/năm nào?", xlabel="Tháng tạo", ylabel="Năm tạo")
    ax.figure.colorbar(im, ax=ax, label="Số repo")
    flat = tab.stack()
    (yr, mo), n = flat.idxmax(), flat.max()
    return [f"Ô đậm nhất: tháng {int(mo)}/{int(yr)} với {int(n):,} repo.",
            "Ô trống có nghĩa là không có repo nào được tạo trong tháng đó trong dữ liệu."]


# ================= Đặc tả 25 biểu đồ =================
FAM1, FAM2, FAM3, FAM4, FAM5 = ("Độ phân bố-độ trải", "Tương quan", "So sánh",
                                "So sánh với tổng thể", "Tiến triển")
CHARTS = [
    dict(n=1, family=FAM1, name="Histogram", kind="ax", fn=c01_histogram, file="01_histogram_stars.png",
         question="Stars tập trung ở khoảng nào?", data="star_count (raw), cắt tại P99 để hiển thị",
         why="Histogram thể hiện hình dạng phân phối của một biến số liên tục.",
         reading="Trục X: số stars; Y: số repo; đường đỏ đứt là median; cột cuối gộp mọi giá trị > P99.",
         limits="Cắt P99 làm mất đuôi khi hiển thị; số liệu đầy đủ vẫn dùng trong thống kê.",
         syntax="ax.hist(s.clip(upper=p99), bins=50, edgecolor='white')"),
    dict(n=2, family=FAM1, name="KDE / Density", kind="ax", fn=c02_kde, file="02_kde_log_stars.png",
         question="Phân phối log(1 + stars) có một hay nhiều đỉnh?",
         data="log1p(star_count), mẫu tối đa 20 000 điểm", why="KDE cho hình dạng phân phối mượt, không phụ thuộc cỡ bin.",
         reading="Trục X: log(1 + stars); Y: mật độ; đỉnh là vùng giá trị phổ biến.",
         limits="Kết quả phụ thuộc bandwidth; số đỉnh là ước lượng.",
         syntax="xs.plot.kde(ax=ax); find_peaks(gaussian_kde(xs)(grid), prominence=0.02*max)"),
    dict(n=3, family=FAM1, name="Box plot", kind="ax", fn=c03_boxplot, file="03_boxplot_log_stars.png",
         question="Median, IQR và ngoại lệ của stars là gì?", data="log1p(star_count)",
         why="Box plot tóm tắt median, IQR và điểm ngoài trong một hình.",
         reading="Vạch giữa là median; hộp là Q1-Q3; điểm ngoài nằm ngoài 1.5×IQR.",
         limits="Quy tắc IQR chỉ là sàng lọc; repo nổi bật có thể hợp lệ.",
         syntax="ax.boxplot(x, vert=False)"),
    dict(n=4, family=FAM1, name="Violin plot", kind="ax", fn=c04_violin, file="04_violin_by_language.png",
         question="Hình dạng phân phối stars có khác giữa các ngôn ngữ?",
         data="log1p(star_count) theo language_group, nhóm n ≥ 30",
         why="Violin cho thấy hình dạng mật độ, không chỉ median.",
         reading="Bề rộng là mật độ ước lượng; đường trong là median; nhãn có n mỗi nhóm.",
         limits="Chỉ nhóm đủ mẫu; violin nhạy với cỡ mẫu.",
         syntax="ax.violinplot(groups, showmedians=True)"),
    dict(n=5, family=FAM1, name="ECDF", kind="ax", fn=c05_ecdf, file="05_ecdf_stars_forks.png",
         question="Bao nhiêu % repo có stars không vượt một ngưỡng?",
         data="star_count và forks_count (raw)", why="ECDF cho đọc percentile trực tiếp và so sánh hai phân phối.",
         reading="Tại x, trục Y là tỷ lệ repo có giá trị ≤ x.",
         limits="Thang symlog khó đọc chính xác ở giá trị lớn.",
         syntax="ax.step(sorted_x, np.arange(1,n+1)/n, where='post')"),
    dict(n=6, family=FAM2, name="Scatter plot", kind="ax", fn=c06_scatter, file="06_scatter_size_vs_stars.png",
         question="Kích thước repo và stars có đi cùng nhau không?",
         data="log1p(size_kb) và log1p(star_count); lấy mẫu để vẽ",
         why="Scatter cho thấy xu hướng và độ rải của cặp biến số.",
         reading="Mỗi chấm là một repo; đám mây rộng là quan hệ yếu.",
         limits="Tương quan không phải nhân quả; hệ số tính trên toàn bộ dữ liệu.",
         syntax="ax.scatter(np.log1p(size), np.log1p(stars), alpha=.25, s=12)"),
    dict(n=7, family=FAM2, name="Correlation heatmap", kind="ax", fn=c07_heatmap, file="07_correlation_heatmap.png",
         question="Cặp biến số nào tương quan mạnh hoặc yếu?",
         data="Các biến số phân tích (không có ID); Spearman",
         why="Ma trận màu tóm tắt nhiều cặp biến cùng lúc.",
         reading="Màu từ −1 (đỏ/xanh tùy thang) đến +1; số trong ô là hệ số.",
         limits="Chỉ mô tả quan hệ thống kê; xem thêm Pearson trong bảng.",
         syntax="corr = m.corr(method='spearman'); ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')"),
    dict(n=8, family=FAM2, name="Hexbin", kind="ax", fn=c08_hexbin, file="08_hexbin_size_stars.png",
         question="Mật độ repo theo kích thước và stars nằm ở vùng nào?",
         data="log1p(size_kb), log1p(star_count)", why="Hexbin giảm chồng điểm khi số quan sát lớn.",
         reading="Ô càng sáng càng nhiều repo (thang log).",
         limits="Kích thước ô ảnh hưởng cách nhìn; giá trị gốc không đổi.",
         syntax="ax.hexbin(x, y, gridsize=35, mincnt=1, bins='log')"),
    dict(n=9, family=FAM2, name="2D histogram", kind="ax", fn=c09_hist2d, file="09_hist2d_stars_forks.png",
         question="Stars và forks cùng tập trung ở vùng nào?",
         data="log1p(star_count), log1p(forks_count)",
         why="Histogram 2D thể hiện mật độ đồng thời của hai biến.",
         reading="Màu là số repo trong mỗi ô.", limits="Phụ thuộc số bin.",
         syntax="ax.hist2d(x, y, bins=35, cmin=1)"),
    dict(n=10, family=FAM2, name="Joint marginal plot", kind="fig", fn=c10_joint, file="10_joint_stars_forks.png",
         question="Stars-forks liên hệ ra sao và từng biến phân phối thế nào?",
         data="log1p(star_count), log1p(forks_count)",
         why="Kết hợp quan hệ cặp và phân phối biên trong một hình.",
         reading="Giữa là scatter; trên và phải là histogram biên.",
         limits="Chỉ hai biến một lúc.",
         syntax="gs = fig.add_gridspec(2,2, width_ratios=(4,1), height_ratios=(1,4))"),
    dict(n=11, family=FAM3, name="Bar chart", kind="ax", fn=c11_bar_language, file="11_bar_language_count.png",
         question="Ngôn ngữ nào có nhiều repo nhất?", data="language_group (gộp nhóm hiếm)",
         why="Bar cho so sánh số lượng giữa các nhóm danh mục.",
         reading="Sắp xếp giảm dần; số trên thanh là số repo.",
         limits="Đếm số repo, không đo popularity.",
         syntax="ax.barh(vc.index, vc.values)"),
    dict(n=12, family=FAM3, name="Grouped bar", kind="ax", fn=c12_grouped_bar, file="12_grouped_bar_stars_forks.png",
         question="Median stars và forks theo ngôn ngữ khác nhau thế nào?",
         data="median star_count và forks_count theo top ngôn ngữ",
         why="Cột cạnh nhau so sánh hai chỉ số cho cùng nhóm.",
         reading="Mỗi nhóm có hai cột: stars và forks; thang symlog.",
         limits="Hai chỉ số khác độ lớn; đọc thứ hạng, không so độ lớn tuyệt đối.",
         syntax="ax.bar(x - w/2, a, w); ax.bar(x + w/2, b, w); ax.set_yscale('symlog')"),
    dict(n=13, family=FAM3, name="Boxplot theo nhóm", kind="ax", fn=c13_boxplot_group, file="13_boxplot_by_language.png",
         question="Phân phối stars giữa top ngôn ngữ có khác nhau không?",
         data="log1p(star_count) theo language_group", why="So sánh phân phối giữa nhiều nhóm.",
         reading="So median, IQR, độ lệch; nhãn có n mỗi nhóm.",
         limits="Nhóm nhỏ có IQR không ổn định.",
         syntax="ax.boxplot(data, showfliers=False)"),
    dict(n=14, family=FAM3, name="Lollipop chart", kind="ax", fn=c14_lollipop, file="14_lollipop_top_repos.png",
         question="Top 10 repo có nhiều stars nhất là những repo nào?",
         data="full_name và star_count", why="Lollipop gọn hơn bar khi nhãn dài.",
         reading="Mỗi repo là một điểm ở đầu nét; dài hơn là nhiều stars hơn.",
         limits="Chỉ là đầu bảng xếp hạng.",
         syntax="ax.hlines(names, 0, stars); ax.plot(stars, names, 'o')"),
    dict(n=15, family=FAM3, name="Point-range plot", kind="ax", fn=c15_pointrange, file="15_pointrange_language.png",
         question="Median stars và khoảng Q1-Q3 theo ngôn ngữ ra sao?",
         data="log1p(star_count): median, Q1, Q3 theo ngôn ngữ",
         why="Vừa vị trí trung tâm vừa độ trải trong một hình.",
         reading="Chấm là median; thanh là Q1-Q3.",
         limits="Thanh là IQR, không phải khoảng tin cậy của median.",
         syntax="ax.errorbar(med, y, xerr=[med-q1, q3-med], fmt='o', capsize=3)"),
    dict(n=16, family=FAM4, name="Pie / Donut", kind="ax", fn=c16_pie, file="16_pie_language_share.png",
         question="Tỷ trọng top ngôn ngữ trong toàn bộ tập là bao nhiêu?",
         data="top 5 language_group + Khác", why="Pie thể hiện tỷ trọng của một toàn thể với ít nhóm.",
         reading="Mỗi lát là một phần của tổng; nhãn có phần trăm.",
         limits="Khó so sánh lát nhỏ; chỉ dùng khi ít nhóm.",
         syntax="ax.pie(vals, labels=labs, autopct='%1.1f%%', wedgeprops=dict(width=.45))"),
    dict(n=17, family=FAM4, name="Waffle chart", kind="ax", fn=c17_waffle, file="17_waffle_wiki_share.png",
         question="Tỷ lệ repo bật Wiki so với tổng là bao nhiêu?", data="has_wiki (TRUE/FALSE)",
         why="Waffle biểu diễn tỷ trọng bằng 100 ô, dễ hiểu với người không quen đọc tỷ lệ.",
         reading="Mỗi ô ≈ 1%; ô màu là nhóm có Wiki.",
         limits="Chỉ thể hiện tỷ trọng, không thể hiện quy mô tuyệt đối.",
         syntax="ax.add_patch(Rectangle((c, 9-r), .9, .9, color=...)) cho 100 ô"),
    dict(n=18, family=FAM4, name="100% stacked bar", kind="ax", fn=c18_stacked100, file="18_100pct_wiki_by_language.png",
         question="Trong từng ngôn ngữ, tỷ lệ repo có Wiki là bao nhiêu?",
         data="language_group × has_wiki, chuẩn hóa theo hàng", why="So sánh tỷ lệ trong nhóm, không phải quy mô mẫu.",
         reading="Mỗi cột tổng 100%; so đoạn 'Có Wiki' giữa các cột.",
         limits="Không cho biết cỡ mẫu từng nhóm; xem bảng đếm.",
         syntax="tab = pd.crosstab(lang, wiki, normalize='index')"),
    dict(n=19, family=FAM4, name="Pareto chart", kind="ax", fn=c19_pareto, file="19_pareto_language.png",
         question="Một số ngôn ngữ chiếm bao nhiêu phần trăm tổng repo?",
         data="Đếm language_group và tỷ lệ tích lũy", why="Pareto cho thấy nhóm nào chiếm phần lớn tổng thể.",
         reading="Cột là số repo; đường là % tích lũy.",
         limits="Phụ thuộc cách gộp nhóm hiếm.",
         syntax="cum = vc.head(12).cumsum()/total*100; ax2 = ax.twinx(); ax2.plot(cum)"),
    dict(n=20, family=FAM4, name="Reference-line comparison", kind="ax", fn=c20_reference_line, file="20_reference_line_median.png",
         question="Median stars của mỗi ngôn ngữ cao hơn hay thấp hơn median toàn bộ?",
         data="median star_count theo ngôn ngữ (n ≥ 30) và median toàn bộ",
         why="Đường tham chiếu cho baseline tổng thể.",
         reading="Đường đỏ đứt là median toàn bộ; thanh vượt đường là cao hơn.",
         limits="Median nhóm nhỏ không ổn định.",
         syntax="ax.axvline(base, ls='--', color='red')"),
    dict(n=21, family=FAM5, name="Line plot theo năm tạo", kind="ax", fn=c21_line_year, file="21_line_repos_per_year.png",
         question="Số repo được tạo mỗi năm thay đổi thế nào?",
         data="created_at → created_year; đếm repo", why="Line thể hiện xu hướng qua năm rời rạc.",
         reading="Mỗi điểm là số repo được tạo trong năm.",
         limits="Snapshot: chỉ repo còn tồn tại; năm cuối có thể chưa đủ.",
         syntax="ax.plot(years, counts, marker='o')"),
    dict(n=22, family=FAM5, name="Area plot", kind="ax", fn=c22_area_year, file="22_area_language_by_year.png",
         question="Cơ cấu top ngôn ngữ theo năm tạo thay đổi thế nào?",
         data="created_year × 5 ngôn ngữ chính", why="Vùng chồng thể hiện thành phần theo thời gian.",
         reading="Chiều cao vùng là số repo; màu là ngôn ngữ.",
         limits="Cohort theo năm tạo, không phải lịch sử stars.",
         syntax="ax.stackplot(years, tab.T.values, labels=langs, alpha=.85)"),
    dict(n=23, family=FAM5, name="Step plot", kind="ax", fn=c23_step_year, file="23_step_cumulative_share.png",
         question="Tỷ lệ repo tích lũy đến mỗi năm tạo là bao nhiêu?",
         data="created_year và tỷ lệ tích lũy", why="Bậc thang phù hợp dữ liệu rời rạc theo năm.",
         reading="Đọc tỷ lệ tích lũy đến mỗi năm.",
         limits="Không phản ánh tăng trưởng stars.",
         syntax="ax.step(years, share, where='post')"),
    dict(n=24, family=FAM5, name="Stacked bar theo cohort", kind="ax", fn=c24_stacked_cohort, file="24_stacked_cohort_language.png",
         question="Cơ cấu ngôn ngữ trong từng cohort năm tạo khác nhau thế nào?",
         data="created_year × 5 ngôn ngữ chính (số lượng)", why="Cột chồng cho thấy số lượng và thành phần của từng cohort.",
         reading="Mỗi cột là một năm; màu là ngôn ngữ.",
         limits="Số lượng tuyệt đối; cohort có cỡ khác nhau.",
         syntax="ax.bar(years, counts, bottom=bottom, label=lang)"),
    dict(n=25, family=FAM5, name="Heatmap tháng-năm", kind="ax", fn=c25_heatmap_month_year, file="25_heatmap_month_year.png",
         question="Repo được tạo nhiều vào tháng và năm nào?",
         data="created_year × created_month, đếm repo", why="Heatmap cho thấy mật độ theo hai chiều thời gian.",
         reading="Ô đậm là nhiều repo; ô trắng là không có repo.",
         limits="Không phân biệt được năm hiện tại chưa đầy đủ.",
         syntax="ax.imshow(pd.crosstab(year, month).values, aspect='auto', cmap='Blues')"),
]


def build_one(spec, df):
    """Vẽ một biểu đồ, lưu PNG, trả về nhận xét tính từ dữ liệu."""
    if spec["kind"] == "fig":
        fig = plt.figure(figsize=(7.5, 7.5))
        facts = spec["fn"](df, fig)
    else:
        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        facts = spec["fn"](df, ax)
    save_figure(fig, spec["file"])
    return facts


def write_notes(results: list) -> None:
    lines = ["# Ghi chú 25 biểu đồ (câu hỏi, dữ liệu, cách đọc, nhận xét tự sinh, giới hạn, syntax)", ""]
    for r in results:
        s = r["spec"]
        lines += [
            f"## {s['n']:02d}. {s['name']} — `{s['file']}`",
            f"*Họ trực quan:* {s['family']}",
            "",
            f"- **Câu hỏi:** {s['question']}",
            f"- **Dữ liệu/biến:** {s['data']}",
            f"- **Vì sao chọn:** {s['why']}",
            f"- **Cách đọc:** {s['reading']}",
            "- **Nhận xét (tính từ dữ liệu):**",
        ] + [f"  - {f}" for f in r["facts"]] + [
            f"- **Giới hạn:** {s['limits']}",
            f"- **Syntax Matplotlib:** `{s['syntax']}`",
            "",
        ]
    save_text("\n".join(lines), "chart_notes.md")


def main() -> None:
    df = read_analysis()
    log.info("Số repo dùng cho biểu đồ: %d", len(df))
    results, catalog = [], []
    for spec in CHARTS:
        facts = build_one(spec, df)
        results.append({"spec": spec, "facts": facts})
        catalog.append({"n": spec["n"], "family": spec["family"], "chart": spec["name"],
                        "file": spec["file"], "status": "đã tạo", "n_rows": int(len(df))})
        log.info("[%02d] %s -> %s", spec["n"], spec["name"], spec["file"])
    save_table(pd.DataFrame(catalog), "chart_catalog.csv")
    write_notes(results)
    fams = pd.Series([c["family"] for c in catalog]).value_counts()
    log.info("Đã tạo %d/25 biểu đồ; phân bố theo họ: %s", len(catalog), fams.to_dict())
    log.info("Hoàn tất 05_visualization_25_charts")


if __name__ == "__main__":
    main()
