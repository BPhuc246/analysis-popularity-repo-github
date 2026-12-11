"""Giai đoạn 7 - Dashboard (Deliverable D7, D8).

Hai chế độ trong cùng một file:
1) Chạy thường: `python analysis/08_dashboard.py`
   - Sinh outputs/figures/dashboard_static.png (KPI và 9 biểu đồ).
   - Sinh outputs/reports/rq_answers.md: trả lời RQ1-RQ6 từ các bảng đã tính.
2) Chạy Streamlit: `streamlit run analysis/08_dashboard.py`
   - Bộ lọc: bản dữ liệu (raw / minmax / scale / zscore), ngôn ngữ, giấy phép, năm tạo, Wiki, Issues.
   - Mỗi biểu đồ kèm câu hỏi, cách đọc, nhận xét tính từ dữ liệu đang lọc, giới hạn và syntax.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_analysis, read_processed, save_figure, save_text  # noqa: E402
from utils.logger import get_logger  # noqa: E402

chart_mod = importlib.import_module("05_visualization_25_charts")
CHARTS = chart_mod.CHARTS
OTHER = "Khác (nhóm hiếm)"
VERSION_COLS = ["star_count", "forks_count", "open_issues_count", "size_kb"]
STATIC_CHARTS = [1, 3, 5, 7, 11, 15, 17, 20, 21]

log = get_logger("08_dashboard")


def in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


# ------------------------- Dữ liệu và KPI -------------------------
def kpis(df: pd.DataFrame) -> dict:
    return {
        "Tổng repo": f"{len(df):,}",
        "Median stars": f"{df['star_count'].median():,.0f}",
        "Median forks": f"{df['forks_count'].median():,.0f}",
        "% có Wiki": f"{100 * df['has_wiki'].astype(float).mean():.1f}%",
        "% có Issues": f"{100 * df['has_issues'].astype(float).mean():.1f}%",
        "% có README": f"{100 * df['has_readme'].astype(float).mean():.1f}%",
        "Số ngôn ngữ": f"{df['primary_language'].nunique():,}",
    }


def version_view(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """Thay các cột số bằng giá trị của bản chuẩn hóa đã chọn (ghép theo repo_id). raw giữ nguyên."""
    if version == "raw":
        return df
    proc = read_processed(version).drop_duplicates(cfg.ID_COL, keep="first")  # tránh nhân đôi hàng khi ghép
    cols = [c for c in VERSION_COLS if c in proc.columns]
    p = proc[[cfg.ID_COL, *cols]].rename(columns={c: f"{c}__{version}" for c in cols})
    out = df.merge(p, on=cfg.ID_COL, how="inner")
    for c in cols:
        out[c] = pd.to_numeric(out[f"{c}__{version}"], errors="coerce")
    return out.drop(columns=[f"{c}__{version}" for c in cols])


# ------------------------- Chế độ tĩnh -------------------------
def static_dashboard(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(18, 14))
    kp = kpis(df)
    fig.text(0.02, 0.965, "GitHub Repository Popularity - Dashboard", fontsize=18, fontweight="bold")
    fig.text(0.02, 0.935, "   |   ".join(f"{k}: {v}" for k, v in kp.items()), fontsize=10, color="dimgray")
    gs = fig.add_gridspec(3, 3, top=0.90, bottom=0.04, hspace=0.55, wspace=0.28)
    for i, n in enumerate(STATIC_CHARTS):
        spec = next(c for c in CHARTS if c["n"] == n)
        ax = fig.add_subplot(gs[i // 3, i % 3])
        spec["fn"](df, ax)
        ax.set_title(f"{n:02d}. {ax.get_title()}", fontsize=10)
    save_figure(fig, "dashboard_static.png")
    log.info("Đã lưu dashboard_static.png")


def rq_answers(df: pd.DataFrame) -> None:
    desc = pd.read_csv(cfg.TABLE_DIR / "descriptive_stats.csv").set_index("variable")
    pairs = pd.read_csv(cfg.TABLE_DIR / "correlation_pairs.csv")
    anova = pd.read_csv(cfg.TABLE_DIR / "anova_results.csv")
    clusters = pd.read_csv(cfg.TABLE_DIR / "cluster_profile.csv") if (cfg.TABLE_DIR / "cluster_profile.csv").exists() else None
    years = df["created_year"].dropna().astype(int).value_counts().sort_index()
    s = df["star_count"].dropna()
    lines = ["# Trả lời các câu hỏi nghiên cứu RQ1-RQ6 (tự sinh từ kết quả tính toán)", "",
             "Lưu ý: dữ liệu là snapshot tại collected_at; không suy ra tăng trưởng stars/forks theo thời gian; "
             "tương quan và khác biệt nhóm không chứng minh nhân quả.", ""]

    r = desc.loc["star_count"]
    lines += ["## RQ1. Phân phối stars/forks lệch ra sao? Có ngoại lệ lớn?", "",
              f"- Median stars = {r['median']:,.0f}, mean = {r['mean']:,.1f}; mean lớn hơn median {r['mean_minus_median']:,.1f} stars.",
              f"- Skewness = {r['skewness']:.2f}; excess kurtosis = {r['excess_kurtosis_fisher']:.2f}: phân phối lệch phải mạnh.",
              f"- {r['outlier_pct_iqr']:.2f}% repo nằm ngoài hàng rào IQR (chỉ đánh dấu, không loại bỏ).",
              f"- {100 * (s == 0).mean():.1f}% repo có 0 stars; {100 * (s > 1000).mean():.2f}% có hơn 1 000 stars.", ""]

    lines += ["## RQ2. Thuộc tính số nào liên hệ với stars/forks?", ""]
    lg = pairs[(pairs["scale"] == "log1p") & (pairs["x"] == "star_count")]
    for _, p in lg.iterrows():
        lines.append(f"- stars ~ {p['y']} (log1p, n={p['n']:,}): Spearman ρ = {p['spearman_rho']:.3f} "
                     f"({p['strength_spearman']}), p_Holm = {p['spearman_p_holm']:.2g}.")
    lines += ["", "Tương quan là quan hệ thống kê, không phải nhân quả.", ""]

    lines += ["## RQ3. Ngôn ngữ, giấy phép, Wiki, Issues có khác biệt về độ phổ biến không?", ""]
    for _, a in anova[anova["dependent"] == "log_stars"].iterrows():
        verdict = "có khác biệt sau hiệu chỉnh Holm" if a["significant_after_holm"] else "chưa đủ bằng chứng"
        extra = " (cohort phản ánh chủ yếu tuổi repo, không phải hiệu quả của năm tạo)" if a["factor"] == "created_year" else ""
        lines.append(f"- {a['factor']} (k = {a['k_groups']}, n = {a['n_total']:,}): {verdict}; "
                     f"p_Holm = {a['p_primary_holm']:.2g}; η² = {a['eta_squared']:.4f}{extra}.")
    lines += ["", "η² nhỏ nghĩa là nhóm giải thích phần rất nhỏ sự biến thiên stars, dù p-value có thể nhỏ.", ""]

    lines += ["## RQ4. Một repo nằm ở đâu so với toàn tập?", ""]
    for thr in (10, 100, 1000, 10000):
        if (s >= thr).any():
            lines.append(f"- Repo có ≥ {thr:,} stars nằm ở khoảng {100 - 100 * (s < thr).mean():.2f} phần trăm cao nhất của tập.")
    lines += [f"- Median stars = {s.median():,.0f} ứng với percentile 50.", ""]

    lines += ["## RQ5. Cơ cấu repo theo năm tạo và ngôn ngữ thay đổi thế nào?", ""]
    if not years.empty:
        lines.append(f"- Năm có nhiều repo nhất: {years.idxmax()} ({years.max():,} repo); năm cuối trong dữ liệu: "
                     f"{years.index[-1]} ({years.iloc[-1]:,} repo, có thể chưa đủ).")
        d = df.dropna(subset=["created_year"]).copy()
        d["created_year"] = d["created_year"].astype(int)
        mid = int(np.median(d["created_year"]))
        top_lang = df["language_group"].value_counts().drop(OTHER, errors="ignore").index[0]
        early = d[d["created_year"] <= mid]["language_group"].eq(top_lang).mean() * 100
        late = d[d["created_year"] > mid]["language_group"].eq(top_lang).mean() * 100
        lines.append(f"- Ngôn ngữ đứng đầu {top_lang}: chiếm {early:.1f}% repo tạo đến {mid} và {late:.1f}% repo tạo sau {mid}.")
    lines += ["- Đây là cohort theo năm tạo của repo còn tồn tại; không phải lịch sử tăng trưởng.", ""]

    lines += ["## RQ6. Các nhóm repo có đặc trưng nào giống nhau?", ""]
    if clusters is not None and not clusters.empty:
        big = clusters.loc[clusters["repo_count"].idxmax()]
        hi = clusters.loc[clusters["median_stars_(không dùng để cụm)"].idxmax()]
        lines.append(f"- K-Means tạo {len(clusters)} cụm (đặc trưng không gồm stars/forks).")
        lines.append(f"- Cụm lớn nhất: cụm {int(big['cluster_id'])} chiếm {big['share_pct']:.1f}% repo.")
        lines.append(f"- Cụm có median stars cao nhất: cụm {int(hi['cluster_id'])} (median = "
                     f"{hi['median_stars_(không dùng để cụm)']:,.0f}); đây là mô tả hậu kiểm, chưa đặt tên cụm.")
    else:
        lines.append("- Chưa có kết quả cluster_profile.csv; chạy 06_group_analysis.py trước.")
    lines += ["", "## Giới hạn tổng quát", "",
              "- Một snapshot; không có lịch sử stars.",
              "- Dữ liệu có thể có repo đã bị xóa hoặc chuyển quyền riêng tư tại thời điểm thu thập.",
              "- Kết luận chỉ đúng với mẫu này."]
    save_text("\n".join(lines) + "\n", "rq_answers.md")
    log.info("Đã ghi rq_answers.md")


# ------------------------- Streamlit -------------------------
# Lucide SVG icons (ISC; https://lucide.dev/license), bundled for offline use.
ICONS = {
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M2 14h4M10 8h4M18 16h4"/>',
    "chart": '<path d="M3 3v18h18M8 16v-3M13 16V8M18 16V5"/>',
    "tag": '<path d="M20 13.5 13.5 20a2 2 0 0 1-2.8 0L3 12.3V3h9.3l7.7 7.7a2 2 0 0 1 0 2.8Z"/><circle cx="7.5" cy="7.5" r=".5"/>',
    "star": '<path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2-5.6-3-5.6 3 1.1-6.2L3 9.6l6.2-.9L12 3Z"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5M3 12a9 3 0 0 0 18 0"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
}

LANGUAGE_CHARTS = {4, 11, 12, 13, 15, 16, 18, 19, 20, 22, 24}


def visible_charts(df):
    single = df["language_group"].nunique() <= 1
    return [c for c in CHARTS if not (single and c["n"] in LANGUAGE_CHARTS)]


def topic_list(value):
    import json
    import ast
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return []
    if not isinstance(value, (list, tuple)):
        return []
    return sorted({v.strip().lower() for v in value if isinstance(v, str) and v.strip()})


def topic_tables(df):
    cols = [cfg.ID_COL, "created_year", "star_count", "forks_count"]
    x = df.drop_duplicates(cfg.ID_COL)[cols].copy()
    x["topic"] = df.drop_duplicates(cfg.ID_COL)["topics"].map(topic_list)
    long = x.explode("topic").dropna(subset=["topic"])
    summary = long.groupby("topic").agg(repo_count=(cfg.ID_COL, "nunique"),
        median_stars=("star_count", "median"), median_forks=("forks_count", "median"))
    summary["share_pct"] = 100 * summary.repo_count / max(len(x), 1)
    return long, summary.sort_values("repo_count", ascending=False).reset_index()


def run_streamlit() -> None:
    import streamlit as st
    from html import escape

    st.set_page_config(page_title="GitHub Repository Analytics", layout="wide")
    st.markdown("""<style>
    .block-container {max-width: 1450px; padding-top: 2rem;}
    [data-testid="stMetric"] {border:1px solid #94a3b855; border-radius:14px; padding:16px;}
    [data-testid="stSidebar"] {border-right:1px solid #94a3b844;}
    .eda-heading {display:flex;align-items:center;gap:10px;font-weight:700;font-size:1.2rem;margin-top:1rem;}
    .eda-icon {display:inline-flex;color:#0d9488;align-items:center;}
    .eda-hero {padding:24px;border:1px solid #94a3b855;border-radius:18px;background:linear-gradient(110deg,#0f766e18,#2563eb12);margin-bottom:18px;}
    .eda-hero h1 {font-size:2rem;margin:0;}
    </style>""", unsafe_allow_html=True)

    def icon(name):
        return '<span class="eda-icon"><svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'+ICONS[name]+'</svg></span>'

    def heading(title, description, symbol="chart"):
        st.markdown(f'<div class="eda-heading">{icon(symbol)}<span>{escape(title)}</span></div>', unsafe_allow_html=True)
        st.caption(description)

    @st.cache_data(show_spinner=False)
    def load():
        return read_analysis()

    base = load()
    st.markdown(f'<div class="eda-hero">{icon("activity")} IE313 / EXPLORATORY DATA ANALYSIS<h1>GitHub Repository Analytics</h1><p>Khám phá các yếu tố liên quan đến mức độ phổ biến của repository.</p></div>', unsafe_allow_html=True)
    with st.sidebar:
        heading("Bộ lọc", "Áp dụng cho KPI, biểu đồ và Topics.", "sliders")
        version = st.selectbox("Bản dữ liệu", ["raw", "log1p", "minmax", "zscore", "robust"])
        langs = sorted(base["language_group"].dropna().unique())
        mode = st.radio("Phạm vi ngôn ngữ", ["Tất cả", "Tùy chọn"], horizontal=True)
        sel_langs = langs if mode == "Tất cả" else st.multiselect("Ngôn ngữ chính (nhóm)", langs, default=langs[:1])
        lics = sorted(base["license_group"].dropna().unique())
        sel_lics = st.multiselect("Giấy phép (nhóm)", lics, default=lics)
        years = base["created_year"].dropna().astype(int)
        y0, y1 = int(years.min()), int(years.max())
        yr = st.slider("Năm tạo repo", y0, y1, (y0, y1)) if y0 < y1 else (y0, y1)
        wiki = st.selectbox("Có Wiki", ["Tất cả", "Có", "Không"])
        issues = st.selectbox("Có Issues", ["Tất cả", "Có", "Không"])
    d = base[base.language_group.isin(sel_langs) & base.license_group.isin(sel_lics)]
    d = d[d.created_year.between(*yr) | d.created_year.isna()]
    for col, choice in [("has_wiki", wiki), ("has_issues", issues)]:
        if choice != "Tất cả":
            d = d[d[col].astype(float) == (1.0 if choice == "Có" else 0.0)]
    st.caption(f"Đang xem {len(d):,} / {len(base):,} repository")
    if d.empty:
        st.warning("Không có repository phù hợp. Hãy điều chỉnh bộ lọc.")
        return
    if version != "raw":
        with st.expander("Thống kê bản chuẩn hóa", expanded=True):
            st.caption("KPI và biểu đồ vẫn dùng đơn vị gốc.")
            proc = read_processed(version)
            st.dataframe(proc[proc[cfg.ID_COL].isin(d[cfg.ID_COL])].drop(columns=cfg.ID_COL).describe())
    single = d.language_group.nunique() <= 1
    if single:
        st.info("Đang xem một nhóm ngôn ngữ; các biểu đồ so sánh ngôn ngữ được ẩn tự động.")
    labels = ["Tổng quan", "Độ phân bố-độ trải", "Tương quan", "So sánh", "So sánh với tổng thể", "Tiến triển", "Topics", "Gom nhóm & ANOVA", "Kết luận"]
    # Radio navigation renders only the selected page, unlike eager Streamlit tabs.
    page = st.radio("Nội dung phân tích", labels, horizontal=True, label_visibility="collapsed")
    if page == "Tổng quan":
        heading("Tổng quan dữ liệu", "Các chỉ số chính của tập repository đang lọc.", "database")
        metrics = kpis(d)
        if single:
            metrics.pop("Số ngôn ngữ", None)
        for i in range(0, len(metrics), 4):
            batch = list(metrics.items())[i:i+4]
            for col, (k, v) in zip(st.columns(len(batch)), batch):
                col.metric(k, v)
        heading("1. Thống kê mô tả (Descriptive Statistics)", "Tóm tắt hướng trung tâm, độ phân tán và hình dạng của các biến số trong tập đang lọc.")
        nums = d[[c for c in cfg.ANALYSIS_NUMERIC if c in d]].apply(pd.to_numeric, errors="coerce")
        stats = nums.describe().T.assign(skewness=nums.skew(), kurtosis=nums.kurt())
        st.dataframe(stats, use_container_width=True)
        heading("2. Chất lượng dữ liệu", "Tỷ lệ thiếu theo cột trong toàn bộ dữ liệu gốc, không áp dụng bộ lọc.")
        path = cfg.TABLE_DIR / "missing_report.csv"
        if path.exists():
            st.dataframe(pd.read_csv(path).sort_values("missing_pct", ascending=False), hide_index=True)
    elif page in labels[1:6]:
        for spec in [c for c in visible_charts(d) if c["family"] == page]:
            heading(f"{spec['n']:02d}. {spec['name']}", spec["question"] + " " + spec["why"])
            with st.container(border=True):
                fig = plt.figure(figsize=(8, 7)) if spec["kind"] == "fig" else plt.figure(figsize=(10, 5.5))
                try:
                    if spec["n"] == 2 and d.star_count.nunique() < 2:
                        st.info("Không đủ giá trị khác nhau để ước lượng KDE.")
                        continue
                    if spec["n"] == 7 and d.star_count.nunique() < 2:
                        st.info("Stars không có biến thiên để tính tương quan.")
                        continue
                    facts = spec["fn"](d, fig if spec["kind"] == "fig" else fig.add_subplot(111))
                    fig.tight_layout()
                    st.pyplot(fig)
                    for fact in facts:
                        st.markdown(f"- {fact}")
                except (ValueError, IndexError, KeyError, np.linalg.LinAlgError) as exc:
                    st.warning(f"Không thể vẽ với tập đang lọc: {exc}")
                finally:
                    plt.close(fig)
                with st.expander("Dữ liệu, cách đọc, giới hạn và syntax"):
                    st.write(spec["data"]); st.write(spec["reading"]); st.write(spec["limits"])
                    st.code(spec["syntax"], language="python")
    elif page == "Topics":
        heading("Phân tích chủ đề", "Khám phá nhãn chủ đề GitHub theo số repository, mức độ phổ biến và cohort năm tạo.", "tag")
        long, summary = topic_tables(d)
        tagged = long[cfg.ID_COL].nunique()
        a,b,c = st.columns(3)
        a.metric("Chủ đề khác nhau", f"{len(summary):,}")
        b.metric("Repo có chủ đề", f"{tagged:,}")
        c.metric("Tỷ lệ có chủ đề", f"{100*tagged/len(d):.1f}%")
        st.caption("Một repo có thể thuộc nhiều topic; tổng tỷ trọng có thể vượt 100%.")
        if summary.empty:
            st.info("Không có topic hợp lệ trong tập đang lọc.")
            return
        top_n = st.selectbox("Số chủ đề hiển thị", [5, 10, 15, 20], index=1)
        top = summary.head(top_n)
        heading("1. Chủ đề phổ biến nhất", "Đếm repository duy nhất theo từng topic và so sánh tỷ trọng trên toàn tập đang lọc.")
        fig, ax = plt.subplots(figsize=(9, max(3, len(top)*.35)))
        ax.barh(top.topic[::-1], top.repo_count[::-1], color="#0d9488"); ax.set_xlabel("Số repository")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.dataframe(top, hide_index=True, use_container_width=True)
        heading("2. Mức độ phổ biến theo chủ đề", "So sánh median stars của các topic đủ ít nhất 30 repository; không suy ra tác động nhân quả.", "star")
        eligible = summary[summary.repo_count >= 30].nlargest(top_n, "median_stars")
        if eligible.empty:
            st.info("Không có chủ đề đủ 30 repository.")
        else:
            fig, ax = plt.subplots(figsize=(9, max(3, len(eligible)*.35)))
            ax.barh(eligible.topic[::-1], eligible.median_stars[::-1], color="#2563eb"); ax.set_xlabel("Median stars")
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.dataframe(eligible, hide_index=True)
        heading("3. Xu hướng chủ đề theo năm tạo", "Đếm repo theo cohort năm tạo hoặc tỷ lệ trong cohort. Topic là nhãn tại snapshot, không phải lịch sử gắn nhãn.", "activity")
        selected = st.multiselect("Chủ đề theo dõi", summary.topic.tolist(), default=summary.topic.head(5).tolist())
        cohort = d.drop_duplicates(cfg.ID_COL).dropna(subset=["created_year"]).groupby("created_year")[cfg.ID_COL].nunique()
        if selected and not cohort.empty:
            trend = pd.crosstab(long.created_year, long.topic).reindex(index=cohort.index, columns=selected, fill_value=0)
            unit = st.radio("Thang đo xu hướng", ["Số repo", "% trong cohort"], horizontal=True)
            if unit != "Số repo":
                trend = trend.div(cohort, axis=0)*100
            fig, ax = plt.subplots(figsize=(10, 4.5)); trend.plot(ax=ax, marker="o"); ax.set_ylabel(unit); ax.set_xlabel("Năm tạo repository")
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption("Năm cuối có thể chưa đầy đủ; không đo tăng trưởng stars hoặc số lần topic được gắn.")
        else:
            st.info("Chọn chủ đề và dữ liệu có năm tạo để xem xu hướng.")
        st.download_button("Tải thống kê Topics (CSV)", summary.to_csv(index=False).encode("utf-8-sig"), "topics_summary.csv", "text/csv")
    elif page == "Gom nhóm & ANOVA":
        st.info("Các bảng dưới đây là kết quả toàn mẫu, không thay đổi theo bộ lọc.")
        for title, desc, name in [("ANOVA", "Kiểm định khác biệt trung bình log stars giữa các nhóm.", "anova_results"), ("Bảng gom nhóm", "Tóm tắt các thuộc tính theo nhóm.", "groupby_summary"), ("Hồ sơ cụm K-Means", "Mô tả đặc trưng của các cụm repository.", "cluster_profile")]:
            heading(title, desc)
            path = cfg.TABLE_DIR / (name + ".csv")
            if path.exists():
                table = pd.read_csv(path)
                if single and "factor" in table:
                    table = table[table.factor != "language_group"]
                st.dataframe(table, hide_index=True)
    else:
        for title, desc, name in [("Thống kê mô tả", "Tóm tắt phân phối toàn mẫu.", "descriptive_stats"), ("Dữ liệu chuẩn hóa", "So sánh các thang đo toàn mẫu.", "normalized_versions_descriptive"), ("TF-IDF Topics", "Trọng số chủ đề tổng hợp toàn mẫu.", "tfidf_topics_summary"), ("TF-IDF Languages", "Trọng số ngôn ngữ tổng hợp toàn mẫu.", "tfidf_languages_summary"), ("TF-IDF Description", "Trọng số từ mô tả toàn mẫu.", "tfidf_description_summary"), ("One-hot Language", "Tần suất đặc trưng ngôn ngữ toàn mẫu.", "onehot_primary_language_summary")]:
            if single and name in {"tfidf_languages_summary", "onehot_primary_language_summary"}: continue
            path = cfg.TABLE_DIR / (name + ".csv")
            if path.exists():
                heading(title, desc); st.dataframe(pd.read_csv(path)); st.download_button("Tải CSV", path.read_bytes(), file_name=path.name, key=name)
        rq = cfg.REPORT_DIR / "rq_answers.md"
        heading("Kết luận nghiên cứu", "Kết quả toàn mẫu và giới hạn diễn giải.")
        if rq.exists():
            text = rq.read_text(encoding="utf-8")
            if single:
                st.caption("Kết luận nghiên cứu bên dưới vẫn mô tả toàn mẫu.")
            st.markdown(text)
        else:
            st.info("Chưa có kết luận.")


def main() -> None:
    if in_streamlit():
        run_streamlit()
        return
    df = read_analysis()
    log.info("Số repo: %d", len(df))
    static_dashboard(df)
    rq_answers(df)
    log.info("Hoàn tất 08_dashboard")


if __name__ == "__main__":
    main()
