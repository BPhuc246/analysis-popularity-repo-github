"""IE313 — Dashboard demo, một file chạy độc lập trong project analysis.

Chạy từ analysis: python -m streamlit run dashboard/app.py
Dữ liệu được đọc từ project, không tải GitHub và không ghi đè pipeline.
Nguồn phương pháp: src/02–08 và feature/preprocessing_manifest.json.
"""
from pathlib import Path
import ast
import html
import inspect
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats
import streamlit as st

APP_VERSION = "2026.12-eda-handoff"
NAV_ITEMS = ["Tổng quan", "Chất lượng", "Thống kê & chuẩn hóa", "25 biểu đồ",
             "Chủ đề & văn bản", "Tương quan", "Gom nhóm & ANOVA", "Kết luận"]
BLUE, TEAL, INK = "#365b7d", "#438780", "#1e293b"
PALETTE = [BLUE, TEAL, "#879cb2", "#acb6c2", "#65758a", "#d1d9e2"]
CLUSTER_COLS = ["repo_age_days", "num_topics", "commits_last_90_days", "size_kb"]
COUNT_COLS = ["size_kb", "open_issues_count", "subscribers_count", "closed_issues_count",
              "total_issues_count", "open_pull_requests_count", "closed_pull_requests_count",
              "merged_pull_requests_count", "commits_last_30_days", "commits_last_90_days",
              "total_commits_count", "total_releases_count"]
LABELS = {"popularity": "Mức độ phổ biến (popularity)", "size_kb": "Dung lượng (KB)",
          "repo_age_days": "Tuổi repository (ngày)", "num_topics": "Số chủ đề",
          "star_count": "Số stars", "forks_count": "Số forks",
          "commits_last_90_days": "Commit trong 90 ngày", "total_commits_count": "Tổng commit",
          "subscribers_count": "Số người theo dõi", "primary_language": "Ngôn ngữ chính",
          "license_key": "Giấy phép", "has_issues": "Bật issues", "has_wiki": "Bật wiki",
          "readme_present": "Có README"}

# Lucide SVG: https://github.com/lucide-icons/lucide/tree/main/icons
# ISC License, Copyright (c) 2026 Lucide Icons and Contributors.
# Permission to use, copy, modify, and/or distribute this software for any
# purpose with or without fee is hereby granted, provided that the above
# copyright notice and this permission notice appear in all copies.
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
# WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
# ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
# WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
# ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
# OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
ICON_PATHS = {
    "chart": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/>'
             '<path d="M13 17V5"/><path d="M8 17v-3"/>',
    "filters": '<path d="M10 5H3"/><path d="M12 19H3"/><path d="M14 3v4"/>'
               '<path d="M16 17v4"/><path d="M21 12h-9"/><path d="M21 19h-5"/>'
               '<path d="M21 5h-7"/><path d="M8 10v4"/><path d="M8 12H3"/>',
}

def icon(name, size=22):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>')

def fmt(value, digits=2):
    if value is None or pd.isna(value):
        return "Không xác định"
    if not np.isfinite(float(value)):
        return str(value)
    return f"{value:,.{digits}f}".translate(str.maketrans({",": ".", ".": ","}))

def pct(n, total):
    return 100.0 * n / total if total else 0.0

def find_root():
    """Hỗ trợ cả analysis/dashboard/app.py và analysis/app.py; không phụ thuộc cwd."""
    here = Path(__file__).resolve()
    for root in (here.parent, *here.parents):
        if (root / "data/processed/github_clean.csv").is_file():
            return root
    raise FileNotFoundError("Đặt app.py trong analysis/dashboard/ hoặc analysis/. "
                            "Cần có data/processed/github_clean.csv và github_features.csv.")

def source_signature(root):
    paths = [root / "data/processed" / x for x in
             ["github_clean.csv", "github_features.csv", "feature_manifest.json", "preprocessing_manifest.json"]]
    paths.append(root / "data/raw/github_repos_chua_chuan_hoa_raw.csv")
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.exists())

def parse_topics(value):
    """JSON/literal an toàn; một topic chỉ được đếm một lần trong mỗi repo."""
    if isinstance(value, (tuple, list)):
        items = value
    elif not isinstance(value, str) or not value.strip():
        return tuple()
    else:
        try:
            items = json.loads(value)
        except (ValueError, TypeError):
            try:
                items = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return tuple()
    if not isinstance(items, (list, tuple)):
        return tuple()
    return tuple(sorted({str(x).strip().lower() for x in items if str(x).strip()}))

def read_bundle(root):
    root = Path(root)
    processed = root / "data/processed"
    clean = pd.read_csv(processed / "github_clean.csv", encoding="utf-8-sig")
    features = pd.read_csv(processed / "github_features.csv", encoding="utf-8-sig")
    for name, frame in [("clean", clean), ("features", features)]:
        if "repo_id" not in frame or frame.repo_id.isna().any() or frame.repo_id.duplicated().any():
            raise ValueError(f"{name}: repo_id thiếu/trùng; không thể nối one-to-one.")
    if set(clean.repo_id) != set(features.repo_id):
        raise ValueError("Tập repo_id của clean và features không khớp. Cần dùng cùng một bộ dữ liệu.")
    if not {"popularity", "primary_language", "license_key"}.issubset(features.columns):
        raise ValueError("github_features.csv thiếu popularity/primary_language/license_key.")
    paired = clean.set_index("repo_id").popularity - features.set_index("repo_id").popularity
    if paired.isna().any() or paired.abs().max() > 1e-7:
        raise ValueError("popularity của clean và features không khớp theo repo_id.")
    # Feature columns là nguồn chính; chỉ thêm các cột chưa có từ clean.
    extra = [c for c in clean.columns if c not in features.columns]
    data = features.merge(clean[["repo_id", *extra]], on="repo_id", validate="one_to_one", how="left")
    data["primary_language"] = data.primary_language.fillna("Unknown").astype(str)
    data["license_key"] = data.license_key.fillna("none").astype(str)
    data["_topics"] = data.get("topics", pd.Series("[]", index=data.index)).map(parse_topics)
    for col, target in [("created_at", "_created_year"), ("pushed_at", "_pushed_year")]:
        data[target] = pd.to_datetime(data.get(col), errors="coerce", utc=True).dt.year
    raw_path = root / "data/raw/github_repos_chua_chuan_hoa_raw.csv"
    raw = pd.read_csv(raw_path, encoding="utf-8-sig") if raw_path.exists() else pd.DataFrame()
    manifest = json.loads((processed / "feature_manifest.json").read_text(encoding="utf-8")) if (processed / "feature_manifest.json").exists() else {}
    return {"data": data, "clean": clean, "features": features, "raw": raw,
            "manifest": manifest, "root": root}

@st.cache_data(show_spinner=False)
def cached_bundle(root, signature):
    return read_bundle(root)

@st.cache_data(show_spinner=False)
def cached_csv(path, mtime):
    return pd.read_csv(path, encoding="utf-8-sig")

def csv_file(path):
    return cached_csv(str(path), path.stat().st_mtime_ns)

def apply_filters(df, languages=(), licenses=(), popularity=(0.0, 1.0), years=(), topic=""):
    mask = df.popularity.between(*popularity)
    if languages:
        mask &= df.primary_language.isin(languages)
    if licenses:
        mask &= df.license_key.isin(licenses)
    if years:
        mask &= df._created_year.isin(years)
    if topic.strip():
        tag = topic.strip().lower()
        mask &= df._topics.map(lambda tags: tag in tags)
    # Target giữ thứ hạng theo toàn mẫu, tuyệt đối không rank lại sau lọc.
    return df.loc[mask].copy()

def describe_numeric(df, columns):
    rows = []
    for col in columns:
        x = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        q1, median, q3 = x.quantile([.25, .5, .75]) if len(x) else (np.nan,)*3
        spread = q3 - q1
        rows.append({"variable": col, "n": len(x), "missing": len(df)-len(x),
                     "mean": x.mean(), "median": median, "std": x.std(ddof=1),
                     "variance": x.var(ddof=1), "min": x.min(), "q1": q1, "q3": q3,
                     "max": x.max(), "iqr": spread, "range": x.max()-x.min(),
                     "skew": x.skew() if len(x) >= 3 and x.nunique() > 1 else np.nan,
                     "excess_kurtosis": x.kurt() if len(x) >= 4 and x.nunique() > 1 else np.nan,
                     "iqr_outliers": int(((x < q1-1.5*spread) | (x > q3+1.5*spread)).sum())})
    return pd.DataFrame(rows)

def topic_long(df):
    if df.empty:
        return pd.DataFrame(columns=["repo_id", "topic", "popularity", "year"])
    return (df[["repo_id", "_topics", "popularity", "_created_year"]]
            .rename(columns={"_topics": "topic", "_created_year": "year"})
            .explode("topic").dropna(subset=["topic"]).drop_duplicates(["repo_id", "topic"]))

def topic_summary(df):
    long = topic_long(df)
    if long.empty:
        return pd.DataFrame(columns=["topic", "repositories", "coverage_pct", "mean_popularity", "median_popularity"])
    result = long.groupby("topic").agg(repositories=("repo_id", "nunique"),
                                       mean_popularity=("popularity", "mean"),
                                       median_popularity=("popularity", "median"))
    result["coverage_pct"] = result.repositories / len(df) * 100
    return result.sort_values(["repositories", "topic"], ascending=[False, True]).reset_index()

def correlation_table(df, columns):
    rows = []
    for col in columns:
        if col == "popularity" or col not in df:
            continue
        pairs = df[[col, "popularity"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        ok = len(pairs) >= 3 and pairs[col].nunique() > 1 and pairs.popularity.nunique() > 1
        rows.append({"variable": col, "n": len(pairs),
                     "pearson": pairs[col].corr(pairs.popularity) if ok else np.nan,
                     "spearman": pairs[col].corr(pairs.popularity, method="spearman") if ok else np.nan})
    return pd.DataFrame(rows, columns=["variable", "n", "pearson", "spearman"])

def compute_anova(df, group_col="primary_language", top_n=5):
    x = df[[group_col, "popularity"]].replace([np.inf, -np.inf], np.nan).dropna()
    names = x[group_col].value_counts().head(top_n).index
    rows, samples, skipped = [], [], []
    for name in names:
        values = x.loc[x[group_col].eq(name), "popularity"].to_numpy(dtype=float)
        if len(values) < 2:
            skipped.append(str(name))
            continue
        samples.append(values)
        rows.append({"group": str(name), "n": len(values), "mean": values.mean(),
                     "median": np.median(values), "std": values.std(ddof=1)})
    groups = pd.DataFrame(rows, columns=["group", "n", "mean", "median", "std"])
    out = {"groups": groups, "samples": samples, "skipped": skipped, "status": "insufficient"}
    if len(samples) < 2:
        out["reason"] = "Cần ít nhất hai nhóm, mỗi nhóm có ít nhất hai repository hợp lệ."
        return out
    combined = np.concatenate(samples)
    within = sum(((v-v.mean())**2).sum() for v in samples)
    if np.ptp(combined) == 0 or within == 0:
        out["reason"] = "Dữ liệu không có biến thiên trong nhóm; không diễn giải ANOVA/F trong trường hợp này."
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a = stats.f_oneway(*samples)
        l = stats.levene(*samples, center="median")
        k = stats.kruskal(*samples)
    between = sum(len(v)*(v.mean()-combined.mean())**2 for v in samples)
    eta = between / ((combined-combined.mean())**2).sum()
    # Welch (1951), cùng công thức scipy.stats.f_oneway(equal_var=False).
    # Tính trực tiếp để tương thích SciPy cũ trước khi thêm equal_var.
    variances = np.array([v.var(ddof=1) for v in samples])
    welch_f = welch_p = welch_df2 = np.nan
    if np.all(variances > 0):
        sizes = np.array([len(v) for v in samples], dtype=float)
        means = np.array([v.mean() for v in samples])
        weights = sizes / variances
        normalized = weights / weights.sum()
        k_groups = len(samples)
        correction = np.sum((1-normalized)**2 / (sizes-1))
        welch_f = (np.sum(weights*(means-np.sum(normalized*means))**2)/(k_groups-1)
                   / (1+2*(k_groups-2)*correction/(k_groups**2-1)))
        welch_df2 = (k_groups**2-1)/(3*correction)
        welch_p = stats.f.sf(welch_f, k_groups-1, welch_df2)
    out.update(status="ok", F=float(a.statistic), p=float(a.pvalue), Levene_p=float(l.pvalue),
               Kruskal_p=float(k.pvalue), eta_squared=float(eta), n=len(combined),
               df1=len(samples)-1, df2=len(combined)-len(samples), Welch_F=welch_f,
               Welch_p=welch_p, Welch_df2=welch_df2)
    return out

@st.cache_data(show_spinner=False, max_entries=6)
def compute_clustering(frame):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from threadpoolctl import threadpool_limits
    x = frame[CLUSTER_COLS].replace([np.inf, -np.inf], np.nan).dropna()
    x = x.loc[(x >= 0).all(axis=1)]
    distinct = len(x.drop_duplicates())
    if len(x) < 6 or distinct < 3:
        return {"status": "insufficient", "reason": "Cần ít nhất 6 repo và 3 cấu hình đặc trưng khác nhau để thử K."}
    upper = min(6, distinct-1, len(x)-1)
    with threadpool_limits(limits=1):
        z = StandardScaler().fit_transform(np.log1p(x))
        models, rows = {}, []
        for k in range(2, upper+1):
            model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(z)
            models[k] = model
            try:
                score = silhouette_score(z, model.labels_, sample_size=min(2000, len(z)), random_state=42)
            except ValueError:
                score = np.nan
            rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": score})
        selection = pd.DataFrame(rows)
        if selection.silhouette.notna().sum() == 0:
            return {"status": "insufficient", "reason": "Mẫu silhouette không đủ nhãn cụm để đánh giá."}
        best = int(selection.loc[selection.silhouette.idxmax(), "k"])
        labels = models[best].labels_
        pca = PCA(n_components=2)
        xy = pca.fit_transform(z)
    profiles = x.assign(cluster=labels, popularity=frame.loc[x.index, "popularity"])
    profiles = profiles.groupby("cluster").agg(n=("popularity", "size"),
                 median_popularity=("popularity", "median"),
                 median_age_days=("repo_age_days", "median"), median_topics=("num_topics", "median"),
                 median_commits_90d=("commits_last_90_days", "median"), median_size_kb=("size_kb", "median"))
    return {"status": "ok", "selection": selection, "k": best, "xy": xy, "labels": labels,
            "profiles": profiles.reset_index(), "n": len(x), "variance": float(pca.explained_variance_ratio_.sum())}

@st.cache_data(show_spinner=False)
def sparse_summary(root, kind, signature):
    p = Path(root) / "data/processed/chuyen_doi_phan_loai"
    stem = "onehot_primary_language" if kind == "onehot" else "tfidf_"+kind
    names_path = p / ("feature_names.csv" if kind == "onehot" else stem+"_features.csv")
    matrix = sparse.load_npz(p / (stem+".npz"))
    names = pd.read_csv(names_path, encoding="utf-8-sig").iloc[:, 0].astype(str)
    if matrix.shape[1] != len(names):
        raise ValueError("Số tên đặc trưng không khớp số cột sparse.")
    counts = np.asarray((matrix != 0).sum(axis=0)).ravel()
    table = pd.DataFrame({"token": names, "nonzero_documents": counts})
    return {"table": table.sort_values("nonzero_documents", ascending=False),
            "rows": matrix.shape[0], "cols": matrix.shape[1],
            "empty_rows": int(((matrix != 0).getnnz(axis=1) == 0).sum())}

def axes(figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    return fig, ax

def compact_plot_syntax(syntax, max_lines=10):
    """Lấy các lệnh vẽ thật từ snippet đầy đủ, không tạo một ví dụ khác biểu đồ.

    Đoạn rút gọn giữ nguyên cả khối for/if chứa lệnh vẽ để không cắt giữa câu
    lệnh. Biến dữ liệu đầu vào được định nghĩa trong phần mã đầy đủ.
    """
    drawing = {"hist", "scatter", "bar", "barh", "pie", "plot", "boxplot", "imshow",
               "fill_between", "stackplot", "errorbar", "stem", "violinplot", "stairs", "ecdf"}
    try:
        tree = ast.parse(syntax)
    except SyntaxError:
        return syntax.strip()
    pieces = []
    used_lines = 0
    for statement in tree.body:
        methods = {node.func.attr for node in ast.walk(statement)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        if not (methods & drawing or "subplots" in methods):
            continue
        piece = ast.unparse(statement)
        line_count = len(piece.splitlines())
        if used_lines + line_count > max_lines and pieces:
            continue
        pieces.append(piece)
        used_lines += line_count
    return "\n".join(pieces) if pieces else syntax.strip()


def figure_annotation(fig):
    """Chú thích lấy từ chính trục/legend đang vẽ để giữ đúng đơn vị và thang đo."""
    details = []
    for axis in fig.axes:
        labels = []
        if axis.get_xlabel():
            labels.append("trục X: " + axis.get_xlabel())
        if axis.get_ylabel():
            labels.append("trục Y: " + axis.get_ylabel())
        if labels:
            detail = "; ".join(labels)
            if detail not in details:
                details.append(detail)
        legend = axis.get_legend()
        if legend is not None:
            labels = [text.get_text() for text in legend.get_texts()]
            if labels:
                details.append("chú giải: " + ", ".join(labels))
        if any(type(patch).__name__ == "Wedge" for patch in axis.patches):
            details.append("mỗi lát là một nhóm repository; nhãn % dùng tổng mẫu trong biểu đồ làm mẫu số")
    return " | ".join(details) or "Tên nhóm và giá trị được ghi trực tiếp trên hình."


def render_report_download(root):
    """Báo cáo là artifact toàn mẫu, tìm bằng đường dẫn tương đối của project."""
    report = Path(root) / "outputs" / "reports" / "eda.docx"
    if not report.is_file():
        return False
    st.download_button("Tải báo cáo EDA (.docx)", data=report.read_bytes(), file_name="eda.docx",
                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                       key="download_eda_report",
                       help="Tải báo cáo toàn bộ dữ liệu đã được tạo trong outputs/reports/eda.docx.")
    st.caption("Báo cáo Word là kết quả toàn mẫu của lần xuất báo cáo; bộ lọc Dashboard không sửa nội dung file này.")
    return True


def card(title, purpose, fig=None, reading="", why="", syntax="", table=None, source="", key=""):
    with st.container(border=True):
        st.subheader(title)
        st.caption("**Mục đích.** " + purpose)
        if fig is not None:
            annotation = figure_annotation(fig)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("**Chú thích hình.** " + annotation)
        elif reading:
            st.info("Không đủ dữ liệu để vẽ biểu đồ trong phạm vi hiện tại.")
        if reading:
            st.markdown("**Đọc hình và số liệu.** " + reading)
        if why:
            st.markdown("**Giải thích.** " + why)
        if source:
            st.caption("**Phạm vi và nguồn.** " + source)
        if syntax:
            st.markdown("**Cú pháp vẽ chính · luôn hiển thị**")
            st.code(compact_plot_syntax(syntax), language="python")
            st.caption("Đây là các lệnh Matplotlib tạo chính hình phía trên. Mở mã đầy đủ để xem cách chuẩn bị dữ liệu và định nghĩa các biến.")
            with st.expander("Mã đầy đủ · chuẩn bị dữ liệu và tạo biểu đồ", expanded=st.session_state.get("show_syntax", False)):
                st.caption("df là dữ liệu đang lọc; ROOT là thư mục analysis; ENCODE_DIR là data/processed/chuyen_doi_phan_loai. "
                           "Các file toàn mẫu được đọc riêng khi có ghi chú. Mã lược bớt thiết lập màu sắc/bố cục.")
                st.code(syntax.strip(), language="python")
        if table is not None:
            with st.expander("Bảng số liệu của biểu đồ"):
                st.dataframe(table, use_container_width=True, hide_index=True)

def render_gallery(df, number, log_view=False):
    item = make_gallery_chart(df, number, log_view=log_view)
    card(**{k: item.get(k, "") for k in ["title", "purpose", "reading", "why", "syntax"]},
         fig=item.get("fig"), table=item.get("table"),
         source=f"Nguồn: clean/features nối theo repo_id · Phạm vi đang lọc: {len(df):,} repo · Đối chiếu notebook 07.")

def show_css():
    st.markdown('''<style>
    .stApp {background:#f4f6f8;color:#1e293b;}
    [data-testid="stHeader"] {background:rgba(244,246,248,.95);}
    .block-container {padding-top:3.3rem;padding-bottom:3rem;max-width:1480px;}
    [data-testid="stSidebar"] {background:#eaf0f5;border-right:1px solid #d8e0e8;}
    [data-testid="stSidebar"] :is(p,label,h1,h2,h3,span,small) {color:#243b53;}
    [data-testid="stSidebar"] [data-baseweb="tag"] span {color:#fff;}
    [data-testid="stMetric"] {background:#fff;border:1px solid #dce3ea;border-radius:12px;padding:17px 20px;}
    [data-testid="stMetricValue"] {color:#203b54;font-size:1.85rem;}
    [data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:12px;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#fff;}
    [data-testid="stCaptionContainer"] p {color:#53677a;opacity:1;}
    [data-testid="stMain"] [role="radiogroup"] {gap:7px;flex-wrap:wrap;}
    [data-testid="stMain"] [role="radiogroup"] label {background:#fff;border:1px solid #d5dfe8;border-radius:8px;padding:7px 11px;}
    [data-testid="stMain"] [role="radiogroup"] label:has(input:checked) {background:#e5edf5;border-color:#365b7d;}
    h1 {font-size:2.05rem!important;letter-spacing:-.035em;color:#1e344b;}
    h2 {font-size:1.55rem!important;} h3 {font-size:1.16rem!important;line-height:1.5!important;}
    .eyebrow {font-size:.72rem;font-weight:700;letter-spacing:.14em;color:#617588;margin:0 0 .5rem;}
    .brand {display:flex;gap:9px;align-items:center;color:#243b53;font-weight:750;font-size:1.12rem;}
    .hero {display:flex;align-items:center;gap:13px;padding:4px 0 5px;}
    .hero-mark {border:1px solid #ccd7e2;background:#e6edf4;border-radius:12px;padding:10px;color:#365b7d;}
    .scope {display:block;background:#edf2f7;border-left:3px solid #6986a3;padding:10px 14px;border-radius:5px;color:#334b62;font-size:.88rem;margin:.3rem 0 1.1rem;}
    div[data-testid="stExpander"] details {background:#fafbfd;border-color:#e0e6ed;}
    @media(max-width:800px){.block-container{padding-left:1rem;padding-right:1rem;}h1{font-size:1.55rem!important;}}
    </style>''', unsafe_allow_html=True)

def reset_filters():
    st.session_state["langs"] = []
    st.session_state["licenses"] = []
    st.session_state["pop"] = (0.0, 1.0)
    st.session_state["years"] = []
    st.session_state["topic_filter"] = ""

def sidebar(full):
    with st.sidebar:
        st.markdown(f'<div class="brand">{icon("chart")} GitHub Analytics</div>', unsafe_allow_html=True)
        st.caption("IE313 · Phân tích thăm dò dữ liệu")
        st.divider()
        st.markdown(f'<div class="brand">{icon("filters",18)} Phạm vi phân tích</div>', unsafe_allow_html=True)
        st.caption("Bỏ trống lựa chọn để lấy tất cả. Popularity giữ nguyên thứ hạng theo mẫu gốc.")
        # Options luôn lấy từ toàn mẫu để chọn một ngôn ngữ không làm widget biến mất.
        languages = st.multiselect("Ngôn ngữ chính", sorted(full.primary_language.unique()), key="langs")
        licenses = st.multiselect("Giấy phép", sorted(full.license_key.unique()), key="licenses")
        popularity = st.slider("Khoảng popularity", 0.0, 1.0, (0.0, 1.0), .01, key="pop")
        years = st.multiselect("Năm tạo repository", sorted(full._created_year.dropna().astype(int).unique()), key="years")
        topic = st.text_input("Chủ đề chính xác (tùy chọn)", key="topic_filter", placeholder="Ví dụ: ai hoặc llm")
        st.button("Đặt lại bộ lọc", on_click=reset_filters, use_container_width=True)
        st.divider()
        st.toggle("Mở sẵn mã đầy đủ dưới biểu đồ", value=False, key="show_syntax")
        st.caption("Mục đích, số liệu, giải thích, chú thích và cú pháp vẽ chính luôn hiện dưới từng biểu đồ. "
                   "Bật công tắc để mở thêm toàn bộ bước chuẩn bị dữ liệu.")
    return apply_filters(full, languages, licenses, popularity, years, topic)

def scope(text):
    st.markdown(f'<div class="scope">{html.escape(text)}</div>', unsafe_allow_html=True)

def kpis(items):
    for column, (label, value, help_text) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=help_text)



# Dashboard gallery fragment. Source: analysis/src/07_visualization.ipynb.
# Keeps the original five families and 25 chart definitions; explanations use
# the currently filtered rows. Parent integrates this fragment into app.py.
import numpy as _g_np
import pandas as _g_pd
import matplotlib.pyplot as _g_plt

G_NAVY = "#26445D"
G_TEAL = "#147D80"
G_GRAY = "#64748B"
G_COLORS = ["#26445D", "#147D80", "#54778D", "#6F999B", "#A6B9C1", "#D2DBDF"]
G_FAMILIES = ["Phân bố và độ trải", "Tương quan", "So sánh", "Thành phần tổng thể", "Theo thời gian"]
G_LABELS = {
    "popularity": "Mức độ phổ biến (popularity)",
    "size_kb": "Kích thước repository (KB)",
    "commits_last_90_days": "Số commit trong 90 ngày",
    "total_commits_count": "Tổng số commit",
    "repo_age_days": "Tuổi repository (ngày)",
    "num_topics": "Số chủ đề của repository",
    "subscribers_count": "Số người theo dõi repository",
    "primary_language": "Ngôn ngữ chính",
    "license_key": "Giấy phép",
    "has_issues": "Trạng thái bật Issues",
    "has_wiki": "Trạng thái bật Wiki",
    "readme_present": "Sự hiện diện của README",
    "star_count": "Số stars",
}

GALLERY_SPECS = [
    {"id": 1, "family": G_FAMILIES[0], "title": "Phân bố mức độ phổ biến", "purpose": "Xem repository tập trung ở mức popularity nào và mức độ trải rộng của chỉ số.", "kind": "hist", "x": "popularity"},
    {"id": 2, "family": G_FAMILIES[0], "title": "Phân bố kích thước repository", "purpose": "Nhận diện mức kích thước phổ biến, độ phân tán và các repository rất lớn.", "kind": "hist", "x": "size_kb"},
    {"id": 3, "family": G_FAMILIES[0], "title": "Phân bố số commit trong 90 ngày", "purpose": "Xem hoạt động gần đây tập trung ở mức nào và có bao nhiêu repository không có commit trong cửa sổ đo.", "kind": "hist", "x": "commits_last_90_days"},
    {"id": 4, "family": G_FAMILIES[0], "title": "Phân bố tổng số commit", "purpose": "Khảo sát chênh lệch quy mô lịch sử commit giữa các repository.", "kind": "hist", "x": "total_commits_count"},
    {"id": 5, "family": G_FAMILIES[0], "title": "Phân bố tuổi repository", "purpose": "Xem các repository trong mẫu có tuổi đời bao lâu và nhóm tuổi nào xuất hiện nhiều.", "kind": "hist", "x": "repo_age_days"},
    {"id": 6, "family": G_FAMILIES[1], "title": "Kích thước và mức độ phổ biến", "purpose": "Kiểm tra repository lớn hơn có thường đi cùng popularity cao hơn trong mẫu hay không.", "kind": "scatter", "x": "size_kb"},
    {"id": 7, "family": G_FAMILIES[1], "title": "Commit trong 90 ngày và mức độ phổ biến", "purpose": "Khảo sát mối liên hệ giữa hoạt động commit gần đây và popularity.", "kind": "scatter", "x": "commits_last_90_days"},
    {"id": 8, "family": G_FAMILIES[1], "title": "Tuổi repository và mức độ phổ biến", "purpose": "Khảo sát mối liên hệ giữa tuổi repository tại snapshot và popularity.", "kind": "scatter", "x": "repo_age_days"},
    {"id": 9, "family": G_FAMILIES[1], "title": "Số chủ đề và mức độ phổ biến", "purpose": "Xem số topic được khai báo có liên hệ với popularity trong mẫu như thế nào.", "kind": "scatter", "x": "num_topics"},
    {"id": 10, "family": G_FAMILIES[1], "title": "Người theo dõi và mức độ phổ biến", "purpose": "Đối chiếu số người theo dõi repository với chỉ số popularity.", "kind": "scatter", "x": "subscribers_count"},
    {"id": 11, "family": G_FAMILIES[2], "title": "Popularity trung bình theo ngôn ngữ", "purpose": "So sánh popularity trung bình giữa tối đa 10 nhóm ngôn ngữ có nhiều repository nhất.", "kind": "bar", "group": "primary_language"},
    {"id": 12, "family": G_FAMILIES[2], "title": "Popularity trung bình theo giấy phép", "purpose": "So sánh popularity trung bình giữa tối đa 10 nhóm giấy phép có nhiều repository nhất.", "kind": "bar", "group": "license_key"},
    {"id": 13, "family": G_FAMILIES[2], "title": "Popularity trung bình theo trạng thái Issues", "purpose": "Đối chiếu popularity trung bình của các repository có và không bật Issues.", "kind": "bar", "group": "has_issues"},
    {"id": 14, "family": G_FAMILIES[2], "title": "Popularity trung bình theo trạng thái Wiki", "purpose": "Đối chiếu popularity trung bình của các repository có và không bật Wiki.", "kind": "bar", "group": "has_wiki"},
    {"id": 15, "family": G_FAMILIES[2], "title": "Popularity trung bình theo README", "purpose": "Đối chiếu popularity trung bình giữa nhóm có README và nhóm không có README.", "kind": "bar", "group": "readme_present"},
    {"id": 16, "family": G_FAMILIES[3], "title": "Cơ cấu repository theo ngôn ngữ", "purpose": "Xem từng ngôn ngữ chiếm bao nhiêu phần trong tập repository đang xét.", "kind": "pie", "group": "primary_language"},
    {"id": 17, "family": G_FAMILIES[3], "title": "Cơ cấu repository theo giấy phép", "purpose": "Xem tỷ trọng các nhóm giấy phép trong tập repository đang xét.", "kind": "pie", "group": "license_key"},
    {"id": 18, "family": G_FAMILIES[3], "title": "Tỷ trọng repository bật Issues", "purpose": "Đo độ phủ của chức năng Issues trong tập repository đang xét.", "kind": "pie", "group": "has_issues"},
    {"id": 19, "family": G_FAMILIES[3], "title": "Tỷ trọng repository bật Wiki", "purpose": "Đo độ phủ của chức năng Wiki trong tập repository đang xét.", "kind": "pie", "group": "has_wiki"},
    {"id": 20, "family": G_FAMILIES[3], "title": "Tỷ trọng repository có README", "purpose": "Đo độ phủ của README trong tập repository đang xét.", "kind": "pie", "group": "readme_present"},
    {"id": 21, "family": G_FAMILIES[4], "title": "Số repository theo năm tạo", "purpose": "So sánh số repository thuộc từng nhóm năm tạo trong mẫu hiện tại.", "kind": "cohort", "date": "created_at", "metric": "count"},
    {"id": 22, "family": G_FAMILIES[4], "title": "Popularity trung vị theo năm tạo", "purpose": "So sánh popularity tại snapshot của các nhóm repository được tạo trong những năm khác nhau.", "kind": "cohort", "date": "created_at", "metric": "popularity"},
    {"id": 23, "family": G_FAMILIES[4], "title": "Stars trung vị theo năm tạo", "purpose": "So sánh số stars tại snapshot giữa các nhóm repository theo năm tạo.", "kind": "cohort", "date": "created_at", "metric": "star_count"},
    {"id": 24, "family": G_FAMILIES[4], "title": "Số repository theo năm push cuối", "purpose": "Xem lần push cuối của các repository trong mẫu rơi vào những năm nào.", "kind": "cohort", "date": "pushed_at", "metric": "count"},
    {"id": 25, "family": G_FAMILIES[4], "title": "Popularity trung vị theo năm push cuối", "purpose": "So sánh popularity tại snapshot giữa các nhóm repository có năm push cuối khác nhau.", "kind": "cohort", "date": "pushed_at", "metric": "popularity"},
]


def _g_fmt(value, digits=3):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "không xác định"
    if not _g_np.isfinite(value):
        return "không xác định"
    if abs(value) >= 1000:
        return f"{value:,.1f}".rstrip("0").rstrip(".")
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _g_num(series):
    return _g_pd.to_numeric(series, errors="coerce").replace([_g_np.inf, -_g_np.inf], _g_np.nan)


def _g_label(value, variable):
    text = str(value)
    if variable in ("has_issues", "has_wiki", "readme_present"):
        text = {"0": "Không (0)", "0.0": "Không (0)", "False": "Không (0)",
                "1": "Có (1)", "1.0": "Có (1)", "True": "Có (1)"}.get(text, text)
    return text


def _g_axes(title, width=8.4, height=4.5):
    fig, ax = _g_plt.subplots(figsize=(width, height), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", fontsize=12, color=G_NAVY, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#D5DEE5")
    ax.tick_params(colors="#425466", labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


def _g_empty(result, reading, why="Không có đủ giá trị hợp lệ để tạo biểu đồ trong phạm vi đang chọn."):
    result.update(fig=None, reading=reading, why=why)
    return result


def _g_pie_text_color(rgba):
    """Choose white or ink by contrast against the actual wedge RGBA on white."""
    rgb = [channel * rgba[3] + 1 - rgba[3] for channel in rgba[:3]]

    def luminance(channels):
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return sum(c * weight for c, weight in zip(linear, (0.2126, 0.7152, 0.0722)))

    background = luminance(rgb)
    ink = luminance((30 / 255, 41 / 255, 59 / 255))
    white_contrast = 1.05 / (background + 0.05)
    ink_contrast = (max(background, ink) + 0.05) / (min(background, ink) + 0.05)
    return "white" if white_contrast >= ink_contrast else "#1e293b"


def make_gallery_chart(df, chart_id, log_view=False):
    """Build one notebook-07 chart and matching explanation for filtered rows.

    df contains authoritative github_features columns, plus star_count,
    created_at and pushed_at joined by repo_id from github_clean.
    log_view only changes the displayed x-axis of eligible hist/scatter plots;
    raw statistics and correlations always refer to the original values.
    """
    spec = next((s for s in GALLERY_SPECS if s["id"] == chart_id), None)
    if spec is None:
        raise ValueError("chart_id phải thuộc khoảng 1 đến 25.")
    result = {"title": spec["title"], "purpose": spec["purpose"], "fig": None,
              "reading": "", "why": "", "syntax": "", "table": _g_pd.DataFrame()}
    if df is None:
        return _g_empty(result, "Chưa có dữ liệu để phân tích.")
    n_all = len(df)
    kind = spec["kind"]
    required = ([spec["x"]] + (["popularity"] if kind == "scatter" else [])
                if kind in ("hist", "scatter") else
                [spec["group"]] + (["popularity"] if kind == "bar" else [])
                if kind in ("bar", "pie") else
                [spec["date"]] + ([spec["metric"]] if spec["metric"] != "count" else []))
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        result["table"] = _g_pd.DataFrame({"missing_column": missing_cols})
        return _g_empty(result, "Thiếu cột cần thiết: " + ", ".join(missing_cols) + ".")

    if kind == "hist":
        column = spec["x"]
        x = _g_num(df[column]).dropna()
        active_log = bool(log_view and column != "popularity" and len(x) and (x >= 0).all())
        transform = "np.log1p(x)" if active_log else "x"
        median_code = "float(np.log1p(x.median()))" if active_log else "float(x.median())"
        xlabel = ("log1p(" + G_LABELS[column] + ")") if active_log else G_LABELS[column]
        result["syntax"] = (
            "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\n"
            f"x = pd.to_numeric(df[{column!r}], errors='coerce')\n"
            "x = x.replace([np.inf, -np.inf], np.nan).dropna()\n"
            f"x_plot = {transform}\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.5), layout='constrained')\n"
            f"counts, edges, _ = ax.hist(x_plot, bins=40, color={G_NAVY!r}, edgecolor='white')\n"
            "if len(x):\n"
            f"    ax.axvline({median_code}, color={G_TEAL!r}, linestyle='--', label='Trung vị')\n"
            f"ax.set_xlabel({xlabel!r})\nax.set_ylabel('Số repository')\nax.legend()"
        )
        if not len(x):
            return _g_empty(result, f"Sau bộ lọc có {n_all:,} repository, nhưng không có giá trị {column} hữu hạn.")
        x_plot = _g_np.log1p(x) if active_log else x
        fig, ax = _g_axes(spec["title"])
        counts, edges, _ = ax.hist(x_plot, bins=40, color=G_NAVY, edgecolor="white", linewidth=0.6)
        median_value = float(_g_np.log1p(x.median())) if active_log else float(x.median())
        ax.axvline(median_value, color=G_TEAL, linestyle="--", linewidth=1.5, label="Trung vị")
        ax.legend(frameon=False, fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Số repository")
        ax.grid(axis="y", alpha=0.18)
        q1, q3 = x.quantile([0.25, 0.75])
        skew = x.skew() if len(x) >= 3 and x.nunique() > 1 else _g_np.nan
        zeros = int(x.eq(0).sum())
        result["reading"] = (
            f"Có {len(x):,}/{n_all:,} repository có dữ liệu hợp lệ; loại {n_all-len(x):,} giá trị thiếu hoặc không hữu hạn. "
            f"Trung bình {_g_fmt(x.mean())}; trung vị {_g_fmt(x.median())}; "
            f"50% giá trị giữa nằm từ {_g_fmt(q1)} đến {_g_fmt(q3)} (IQR = {_g_fmt(q3-q1)}). "
            f"Khoảng giá trị {_g_fmt(x.min())}–{_g_fmt(x.max())}; độ lệch (skewness) {_g_fmt(skew)}. "
            "Các thống kê này dùng đơn vị gốc."
        )
        reasons = ["Chiều cao mỗi cột là số repository nằm trong một trong 40 khoảng giá trị có độ rộng bằng nhau trên trục đang hiển thị."]
        if x.nunique() == 1:
            reasons.append("Mọi giá trị đều bằng nhau nên toàn bộ repository tập trung trong một cột; mẫu này không có độ phân tán của biến.")
        elif _g_np.isfinite(skew) and skew > 1:
            reasons.append("Độ lệch dương lớn cho thấy đuôi phải dài: một số giá trị lớn kéo trung bình lên và nới rộng trục, khiến phần đông repository có thể dồn về phía trái.")
        elif _g_np.isfinite(skew) and skew < -1:
            reasons.append("Độ lệch âm lớn cho thấy đuôi phân phối kéo về phía giá trị thấp; chỉ nhìn trung bình sẽ chưa mô tả đầy đủ hình dạng.")
        else:
            reasons.append("Skewness mô tả mức bất đối xứng của phân phối; riêng chỉ số này không đủ để kết luận dữ liệu có phân phối chuẩn.")
        if column != "popularity":
            reasons.append(f"Có {zeros:,} giá trị bằng 0 ({zeros/len(x):.1%}); giá trị 0 được giữ trong thống kê.")
        else:
            reasons.append("Popularity là trung bình thứ hạng phần trăm của stars và forks trên toàn bộ dữ liệu đã cung cấp; giá trị này không phải xác suất thành công của repository.")
        if active_log:
            reasons.append("Trục x dùng log1p(x) = ln(1+x), giúp nén đuôi lớn mà vẫn giữ giá trị 0; các repository không bị loại bỏ vì phép biến đổi.")
        elif log_view and column != "popularity" and (x < 0).any():
            reasons.append("Không áp dụng log1p vì có giá trị âm; biểu đồ giữ đơn vị gốc để tránh che giấu dữ liệu bất thường.")
        result.update(fig=fig, why=" ".join(reasons), table=_g_pd.DataFrame({
            "bin_left_log1p" if active_log else "bin_left": edges[:-1],
            "bin_right_log1p" if active_log else "bin_right": edges[1:],
            "repository_count": counts.astype(int),
        }))
        return result

    if kind == "scatter":
        column = spec["x"]
        pairs = _g_pd.DataFrame({column: _g_num(df[column]), "popularity": _g_num(df["popularity"])}).dropna()
        active_log = bool(log_view and len(pairs) and pairs[column].ge(0).all())
        xlabel = "log1p(" + G_LABELS[column] + ")" if active_log else G_LABELS[column]
        transform = f"np.log1p(pairs[{column!r}])" if active_log else f"pairs[{column!r}]"
        result["syntax"] = (
            "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\n"
            f"pairs = df[[{column!r}, 'popularity']].apply(pd.to_numeric, errors='coerce')\n"
            "pairs = pairs.replace([np.inf, -np.inf], np.nan).dropna()\n"
            f"x_plot = {transform}\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.5), layout='constrained')\n"
            f"ax.scatter(x_plot, pairs['popularity'], s=10, alpha=0.30, color={G_NAVY!r}, edgecolors='none', rasterized=True)\n"
            f"ax.set_xlabel({xlabel!r})\nax.set_ylabel('Mức độ phổ biến (popularity)')\n"
            "# Hệ số dùng biến gốc, kể cả khi trục x đang hiển thị log1p.\n"
            f"pearson = pairs[{column!r}].corr(pairs['popularity'], method='pearson')\n"
            f"spearman = pairs[{column!r}].corr(pairs['popularity'], method='spearman')"
        )
        if not len(pairs):
            return _g_empty(result, f"Có {n_all:,} repository sau lọc, nhưng không có cặp {column} và popularity cùng hợp lệ.")
        can_corr = len(pairs) >= 2 and pairs[column].nunique() > 1 and pairs["popularity"].nunique() > 1
        pearson = pairs[column].corr(pairs["popularity"], method="pearson") if can_corr else _g_np.nan
        spearman = pairs[column].corr(pairs["popularity"], method="spearman") if can_corr else _g_np.nan
        x_plot = _g_np.log1p(pairs[column]) if active_log else pairs[column]
        fig, ax = _g_axes(spec["title"])
        ax.scatter(x_plot, pairs["popularity"], s=10, alpha=0.30, color=G_NAVY, edgecolors="none", rasterized=True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mức độ phổ biến (popularity)")
        ax.grid(alpha=0.18)
        result["reading"] = (
            f"Mỗi điểm là một repository; có {len(pairs):,}/{n_all:,} cặp hợp lệ, loại {n_all-len(pairs):,} cặp thiếu hoặc không hữu hạn. "
            f"Pearson r = {_g_fmt(pearson)}; Spearman ρ = {_g_fmt(spearman)}. "
            f"Trung vị {column} = {_g_fmt(pairs[column].median())}; trung vị popularity = {_g_fmt(pairs.popularity.median())}. "
            "Hệ số và trung vị được tính trên dữ liệu gốc."
        )
        reasons = ["Pearson mô tả liên hệ tuyến tính; Spearman mô tả liên hệ giữa thứ hạng nên thường ít nhạy với đuôi giá trị lớn hơn."]
        if not can_corr:
            reasons.append("Không đủ hai giá trị phân biệt ở cả hai biến để tính tương quan; việc vẫn vẽ được điểm không làm hệ số tương quan trở nên xác định.")
        elif spearman > 0:
            reasons.append("Spearman dương thể hiện xu hướng cùng chiều về thứ hạng trong mẫu; độ lớn hệ số cho biết mức liên hệ, không cho biết tác động nhân quả.")
        elif spearman < 0:
            reasons.append("Spearman âm thể hiện xu hướng ngược chiều về thứ hạng trong mẫu; đây không phải bằng chứng một biến làm giảm biến kia.")
        else:
            reasons.append("Spearman bằng 0 không loại trừ mọi dạng quan hệ phi tuyến.")
        if column == "num_topics":
            reasons.append("Số topic là biến đếm nguyên nên nhiều điểm có cùng hoành độ, tạo thành các dải thẳng đứng.")
        if active_log:
            reasons.append("Chỉ trục x dùng log1p để tách các điểm nhỏ đang chồng lấp; hệ số Pearson hiển thị vẫn là hệ số của biến gốc, không phải của log1p.")
        elif log_view and pairs[column].lt(0).any():
            reasons.append("Có giá trị âm nên biểu đồ giữ trục x gốc thay vì tự loại bỏ dữ liệu để lấy log.")
        reasons.append("Dữ liệu quan sát và thời điểm đo các trường có thể khác nhau; không dùng đồ thị này để khẳng định nguyên nhân hoặc dự báo tăng trưởng.")
        data_table = pairs.copy()
        if active_log:
            data_table[column + "_display_log1p"] = x_plot
        result.update(fig=fig, why=" ".join(reasons), table=data_table.reset_index(drop=True))
        return result

    if kind == "bar":
        column = spec["group"]
        data = _g_pd.DataFrame({column: df[column], "popularity": _g_num(df["popularity"])})
        groups_all = data.groupby(column, observed=True, dropna=True)["popularity"].agg(["mean", "size", "count", "median"])
        groups = groups_all.sort_values("size", ascending=False).head(10)
        labels = [_g_label(v, column) for v in groups.index]
        result["syntax"] = (
            "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\n"
            f"data = df[[{column!r}, 'popularity']].copy()\n"
            "data['popularity'] = pd.to_numeric(data['popularity'], errors='coerce').replace([np.inf, -np.inf], np.nan)\n"
            f"groups = (data.groupby({column!r}, observed=True)['popularity']\n"
            "          .agg(['mean', 'size', 'count', 'median'])\n"
            "          .sort_values('size', ascending=False).head(10))\n"
            f"labels = {labels!r}  # Nhãn theo đúng thứ tự các nhóm đang hiển thị.\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.5), layout='constrained')\n"
            f"ax.barh(range(len(groups)), groups['mean'], color={G_NAVY!r})\n"
            "ax.set_yticks(range(len(groups)), labels)\nax.invert_yaxis()\n"
            "ax.set_xlabel('Popularity trung bình')\n"
            "# 'size': tổng repo của nhóm; 'count': số popularity hợp lệ.\n"
            "# Top 10 được chọn theo 'size', không chọn theo mean cao nhất."
        )
        if groups.empty or groups["mean"].notna().sum() == 0:
            return _g_empty(result, f"Có {n_all:,} repository sau lọc, nhưng không có nhóm {column} với popularity hợp lệ.")
        fig, ax = _g_axes(spec["title"], height=max(4.0, 0.36 * len(groups) + 1.4))
        ypos = _g_np.arange(len(groups))
        ax.barh(ypos, groups["mean"], color=G_NAVY)
        ax.set_yticks(ypos, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Popularity trung bình")
        ax.grid(axis="x", alpha=0.18)
        valid_means = groups["mean"].dropna()
        highest = valid_means.idxmax()
        lowest = valid_means.idxmin()
        shown_n = int(groups["size"].sum())
        observed_n = int(groups["count"].sum())
        result["reading"] = (
            f"Hiển thị {len(groups):,}/{len(groups_all):,} nhóm có nhiều repository nhất: {shown_n:,}/{n_all:,} repository sau lọc "
            f"({shown_n/n_all:.1%} nếu tính trên toàn phạm vi lọc), trong đó {observed_n:,} giá trị popularity hợp lệ. "
            f"Nhóm {_g_label(highest, column)} có mean lớn nhất trong các nhóm đang hiển thị: {_g_fmt(valid_means.loc[highest])} "
            f"(n hợp lệ = {int(groups.loc[highest, 'count']):,}). "
            f"Mean nhỏ nhất là {_g_fmt(valid_means.loc[lowest])} ở nhóm {_g_label(lowest, column)}."
        )
        reasons = ["Độ dài thanh là mean popularity, không phải số repository; thứ tự nhóm được chọn theo lượng mẫu. Số lượng nhóm mất cân bằng có thể làm mean của nhóm nhỏ kém ổn định hơn."]
        if len(groups) < 2:
            reasons.append("Sau bộ lọc chỉ còn một nhóm; thanh vẫn được vẽ để mô tả nhóm đó nhưng không thể so sánh giữa các nhóm.")
        reasons.append("Chênh lệch mean quan sát chưa kiểm soát tuổi repo, chủ đề hoặc quy mô; không kết luận ngôn ngữ hay việc bật một chức năng gây ra khác biệt popularity.")
        missing_group = int(data[column].isna().sum())
        if missing_group:
            reasons.append(f"Có {missing_group:,} repository thiếu nhãn nhóm nên không tham gia phép groupby này.")
        if column == "primary_language" and "Unknown" in groups.index:
            reasons.append("Unknown là nhóm thiếu thông tin ngôn ngữ, không phải tên một ngôn ngữ lập trình.")
        if column == "license_key" and "none" in groups.index:
            reasons.append("none là mã nhóm không có thông tin giấy phép trong file features; không đồng nghĩa mọi repository của nhóm có cùng điều kiện pháp lý.")
        result.update(fig=fig, why=" ".join(reasons), table=groups.rename(columns={"size": "repository_count", "count": "valid_popularity_n"}).reset_index())
        return result

    if kind == "pie":
        column = spec["group"]
        values = df[column].astype("object").where(df[column].notna(), "Missing")
        full_counts = values.value_counts()
        other_label = "Khác (ngoài top 5)"
        while other_label in full_counts.index:
            other_label += "*"
        counts = _g_pd.concat([full_counts.head(5), _g_pd.Series({other_label: full_counts.iloc[5:].sum()})])
        counts = counts[counts > 0]
        labels = [_g_label(v, column) for v in counts.index]
        result["syntax"] = (
            "import pandas as pd\nimport matplotlib.pyplot as plt\n\n"
            + inspect.getsource(_g_pie_text_color).rstrip() + "\n\n"
            f"values = df[{column!r}].astype('object')\n"
            "counts = values.where(values.notna(), 'Missing').value_counts()\n"
            f"counts = pd.concat([counts.head(5), pd.Series({{{other_label!r}: counts.iloc[5:].sum()}})])\n"
            "counts = counts[counts > 0]\n"
            f"labels = {labels!r}\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.5), layout='constrained')\n"
            f"wedges, labels_text, percentage_text = ax.pie(counts, labels=labels, autopct='%1.1f%%', startangle=90, colors={G_COLORS!r},\n"
            "       wedgeprops={'edgecolor': 'white', 'linewidth': 1}, textprops={'fontsize': 9})\n"
            "for wedge, text in zip(wedges, percentage_text):\n"
            "    text.set_color(_g_pie_text_color(wedge.get_facecolor()))\n"
            "ax.axis('equal')\n"
            "# Mẫu số là tổng số repo sau lọc; nhóm Khác giữ các repo ngoài top 5."
        )
        if counts.empty:
            return _g_empty(result, "Không có repository trong phạm vi lọc để tính tỷ trọng.")
        fig, ax = _g_axes(spec["title"])
        wedges, labels_text, percentage_text = ax.pie(
            counts, labels=labels, autopct="%1.1f%%", startangle=90, colors=G_COLORS,
            wedgeprops={"edgecolor": "white", "linewidth": 1}, textprops={"fontsize": 9})
        for wedge, text in zip(wedges, percentage_text):
            text.set_color(_g_pie_text_color(wedge.get_facecolor()))
        ax.axis("equal")
        total = int(counts.sum())
        biggest = counts.idxmax()
        other_n = int(counts.get(other_label, 0))
        result["reading"] = (
            f"Mẫu số là {total:,}/{n_all:,} repository sau lọc. Phần lớn nhất trên biểu đồ là {_g_label(biggest, column)}: "
            f"{int(counts.loc[biggest]):,} repository, chiếm {counts.loc[biggest]/total:.1%}. "
            f"Có {len(full_counts):,} nhóm gốc; {other_n:,} repository ngoài top 5 được gộp vào phần Khác."
        )
        reasons = ["Diện tích lát cắt tỷ lệ với số repository, không thể hiện stars hoặc mean popularity. Các nhóm loại trừ nhau nên tổng tỷ trọng trên biểu đồ bằng 100% trước khi làm tròn."]
        if other_n:
            reasons.append("Khác là tổng nhiều nhóm còn lại, không phải một ngôn ngữ hay giấy phép riêng.")
        if len(full_counts) == 1:
            reasons.append("Bộ lọc chỉ giữ một nhóm nên lát cắt chiếm 100%; đó là đặc điểm của phạm vi được chọn, không phải cơ cấu của toàn GitHub.")
        else:
            reasons.append("Nhóm chiếm tỷ trọng lớn chỉ xuất hiện nhiều trong tập dữ liệu này; không đủ cơ sở suy rộng thành thị phần của toàn GitHub.")
        result.update(fig=fig, why=" ".join(reasons), table=_g_pd.DataFrame({
            column: counts.index.astype(str), "display_label": labels,
            "repository_count": counts.to_numpy(dtype=int), "share_pct": counts.to_numpy() / total * 100,
            "aggregated_other": [v == other_label for v in counts.index],
        }))
        return result

    date_column, metric = spec["date"], spec["metric"]
    parsed = _g_pd.to_datetime(df[date_column], errors="coerce", utc=True)
    year = parsed.dt.year
    temp = _g_pd.DataFrame({"year": year})
    if metric != "count":
        temp[metric] = _g_num(df[metric])
    temp = temp.loc[temp.year.notna()].copy()
    temp["year"] = temp["year"].astype(int)
    syntax_prefix = (
        "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\n"
        f"year = pd.to_datetime(df[{date_column!r}], errors='coerce', utc=True).dt.year\n"
        "temp = pd.DataFrame({'year': year})\n"
    )
    if metric != "count":
        syntax_prefix += f"temp[{metric!r}] = pd.to_numeric(df[{metric!r}], errors='coerce').replace([np.inf, -np.inf], np.nan)\n"
    syntax_prefix += "temp = temp.dropna(subset=['year'])\ntemp['year'] = temp['year'].astype(int)\n"
    metric_code = "groups.size().reindex(years, fill_value=0)" if metric == "count" else f"groups[{metric!r}].median().reindex(years)"
    ylabel = "Số repository" if metric == "count" else ("Stars trung vị tại snapshot" if metric == "star_count" else "Popularity trung vị tại snapshot")
    xlabel = "Năm tạo repository" if date_column == "created_at" else "Năm push cuối"
    result["syntax"] = syntax_prefix + (
        "if not temp.empty:\n"
        "    years = pd.Index(range(int(temp.year.min()), int(temp.year.max()) + 1), name='year')\n"
        "    groups = temp.groupby('year')\n"
        f"    y = {metric_code}\n"
        "    fig, ax = plt.subplots(figsize=(8.4, 4.5), layout='constrained')\n"
        f"    ax.plot(y.index, y.values, marker='o', color={G_NAVY!r}, linewidth=1.8)\n"
        "    ax.set_xticks(years)\n"
        f"    ax.set_xlabel({xlabel!r})\n    ax.set_ylabel({ylabel!r})\n"
        "# Năm không có dữ liệu: count=0, median=NaN; không nội suy median.\n"
        "# Đây là so sánh cohort trong mẫu snapshot, không phải lịch sử tăng trưởng."
    )
    if temp.empty:
        return _g_empty(result, f"Không có ngày {date_column} hợp lệ trong {n_all:,} repository sau lọc.")
    years = _g_pd.Index(range(int(temp.year.min()), int(temp.year.max()) + 1), name="year")
    groups = temp.groupby("year")
    sizes = groups.size().reindex(years, fill_value=0)
    if metric == "count":
        y = sizes
        n_used = len(temp)
        valid_metric_n = sizes
    else:
        y = groups[metric].median().reindex(years)
        valid_metric_n = groups[metric].count().reindex(years, fill_value=0)
        n_used = int(valid_metric_n.sum())
    plot_table = _g_pd.DataFrame({"year": years, "repository_count": sizes.to_numpy(),
                                 "valid_metric_n": valid_metric_n.to_numpy(),
                                 "count" if metric == "count" else "median_" + metric: y.to_numpy()})
    result["table"] = plot_table
    if y.notna().sum() == 0:
        return _g_empty(result, f"Có {len(temp):,} ngày hợp lệ nhưng không có giá trị {metric} để tính trung vị.")
    fig, ax = _g_axes(spec["title"])
    ax.plot(y.index, y.values, marker="o", color=G_NAVY, linewidth=1.8)
    ax.set_xticks(years)
    if len(years) > 12:
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if metric == "count":
        ax.set_ylim(bottom=0)
    ax.grid(alpha=0.18)
    finite_y = y.dropna()
    peak_year = int(finite_y.idxmax())
    source_min = parsed.dropna().min().strftime("%d/%m/%Y")
    source_max = parsed.dropna().max().strftime("%d/%m/%Y")
    result["reading"] = (
        f"Có {len(temp):,}/{n_all:,} repository với {date_column} hợp lệ, thuộc {int((sizes > 0).sum()):,} nhóm năm có dữ liệu; "
        f"loại {n_all-len(temp):,} ngày thiếu hoặc không đọc được. Khoảng ngày của dữ liệu đang chọn: {source_min}–{source_max}. "
        f"Có {n_used:,} repository đóng góp vào chỉ số được vẽ. Giá trị cao nhất ở nhóm năm {peak_year}: "
        f"{_g_fmt(finite_y.loc[peak_year])} ({ylabel.lower()}); nhóm này có {int(sizes.loc[peak_year]):,} repository."
    )
    reasons = ["Mỗi điểm tóm tắt các repository thuộc một nhóm năm khác nhau. Đường nối giúp đọc các nhóm theo thứ tự; không theo dõi cùng một repository qua nhiều thời điểm."]
    if date_column == "created_at":
        reasons.append("Năm đầu và năm cuối có thể chỉ bao phủ một phần năm; số lượng giữa các năm còn chịu ảnh hưởng của cách lấy mẫu và bộ lọc.")
    else:
        reasons.append("pushed_at là thời điểm push cuối của mỗi repository, không phải tổng số push hoặc lịch sử hoạt động trong năm.")
    if metric != "count":
        reasons.append("Trung vị được tính từ chỉ số snapshot, nên không gọi chênh lệch giữa các nhóm năm là mức tăng trưởng stars hoặc popularity theo thời gian. Quy mô nhóm cần được đọc cùng trung vị.")
    if len(finite_y) == 1:
        reasons.append("Chỉ còn một nhóm năm có giá trị nên không có đủ điểm để mô tả thay đổi giữa các năm.")
    if (sizes == 0).any():
        reasons.append("Các năm không có repository vẫn được giữ: số lượng bằng 0, còn trung vị để trống và đường không nội suy qua khoảng trống.")
    result.update(fig=fig, why=" ".join(reasons))
    return result



def page_overview(bundle, df):
    full, raw = bundle["data"], bundle["raw"]
    has_topics = int(df._topics.map(bool).sum())
    kpis([("Repository đang xem", fmt(len(df), 0), "Số dòng sau bộ lọc; một repo_id là một repository."),
          ("Độ phủ so với mẫu sạch", fmt(pct(len(df), len(full)), 1)+"%", "Mẫu số là toàn bộ github_clean.csv."),
          ("Trung vị popularity", fmt(df.popularity.median(), 3), "Target giữ nguyên sau lọc, thang thứ hạng từ 0 đến 1."),
          ("Repository có chủ đề", fmt(pct(has_topics, len(df)), 1)+"%", "Ít nhất một topic trong JSON gốc.")])
    st.markdown("### Đọc bộ dữ liệu trước khi đọc biểu đồ")
    st.write(f"Bộ dữ liệu có **{fmt(len(raw), 0)} dòng raw**, **{fmt(len(full), 0)} repository sạch** "
             f"và **{fmt(len(bundle['features']), 0)} dòng đặc trưng**. "
             "Các bảng clean và features được nối bằng `repo_id`, có kiểm tra khóa duy nhất.")
    with st.expander("Popularity được tính như thế nào?", expanded=False):
        st.latex(r"popularity = \frac{rank_{pct}(stars)+rank_{pct}(forks)}{2}")
        st.write("Đây là trung bình thứ hạng phần trăm của stars và forks trong mẫu dữ liệu. "
                 "Giá trị gần 1 biểu thị thứ hạng cao trong mẫu; không phải xác suất thành công. "
                 "Trung bình toàn mẫu gần 0,5 là hệ quả của cách dựng thứ hạng. Khi lọc, target không được tính lại.")
        st.code("expected = (clean['star_count'].rank(pct=True)\n"
                "            + clean['forks_count'].rank(pct=True)) / 2", language="python")
    if df.empty:
        st.info("Hãy bỏ bớt điều kiện hoặc bấm Đặt lại bộ lọc để xem biểu đồ.")
        return
    left, right = st.columns(2)
    with left:
        render_gallery(df, 1)
    with right:
        counts = df.primary_language.value_counts().head(8)
        fig, ax = axes((7, 4))
        ordered = counts.sort_values()
        bars = ax.barh(ordered.index, ordered.values, color=BLUE)
        ax.bar_label(bars, padding=4, fontsize=9)
        ax.set_xlim(0, counts.max()*1.23)
        ax.set_xlabel("Số repository"); ax.grid(axis="x", alpha=.15)
        card("Ngôn ngữ chính trong mẫu đang xem", "Nhìn nhanh quy mô các nhóm ngôn ngữ và độ tập trung của mẫu.", fig,
             f"{counts.index[0]} có {fmt(counts.iloc[0], 0)} repo, chiếm {fmt(pct(counts.iloc[0], len(df)), 1)}% "
             f"trong {fmt(len(df), 0)} repo đang xem. {len(counts)} nhóm hiển thị bao phủ "
             f"{fmt(pct(counts.sum(), len(df)), 1)}% mẫu.",
             "Một repo được gán một ngôn ngữ chính. Cột dài thể hiện nhiều repo hơn, không thể hiện chất lượng ngôn ngữ. "
             + ("Chỉ có một nhóm nên biểu đồ vẫn hiển thị nhưng không có nhóm khác để so sánh." if len(counts)==1 else "Unknown là nhóm chưa xác định ngôn ngữ."),
             "counts = df['primary_language'].value_counts().head(8).sort_values()\n"
             "fig, ax = plt.subplots()\nax.barh(counts.index, counts.values)\nax.set_xlabel('Số repository')",
             counts.rename_axis("language").reset_index(name="repositories"), "Nguồn: features · Bộ lọc hiện tại.")
    st.caption("Gợi ý demo: chọn Python ở thanh trái → quan sát số mẫu và phân phối → thêm JavaScript → Đặt lại bộ lọc. "
               "Tiếp tục các mục trên thanh menu để giải thích từng bước EDA.")


def page_quality(bundle, df):
    scope("Toàn bộ dữ liệu nguồn · Các thống kê chất lượng ở trang này không chịu tác động của bộ lọc.")
    rows = []
    for name in ["raw", "clean", "features"]:
        x = bundle[name]
        rows.append({"Nguồn": name, "Số dòng": len(x), "Số cột": len(x.columns),
                     "ID trùng": int(x.repo_id.duplicated().sum()) if "repo_id" in x else None,
                     "Ô thiếu (%)": float(x.isna().to_numpy().mean()*100) if x.size else None})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    log = bundle["manifest"].get("log", {})
    if log:
        st.write("Manifest của bước xử lý ghi nhận trạng thái enrichment: " +
                 ", ".join(f"**{html.escape(str(k))}: {fmt(v,0)}**" for k,v in log.get("status_counts", {}).items()) + ".")
    clean = bundle["clean"]
    missing = clean.isna().mean().mul(100).sort_values(ascending=False)
    visible = missing[missing > 0].head(12).sort_values()
    fig, ax = axes((9, 4.5))
    if len(visible):
        bars=ax.barh(visible.index, visible.values, color=BLUE); ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.set_xlim(0,115); ax.set_xlabel("Tỷ lệ giá trị thiếu (%)"); ax.grid(axis="x", alpha=.15)
    else:
        ax.text(.5,.5,"Không có ô thiếu",ha="center",va="center",transform=ax.transAxes)
    missing_table = pd.DataFrame({"variable": clean.columns, "missing": clean.isna().sum().values,
                                  "missing_pct": clean.isna().mean().values*100})
    card("Độ phủ của từng trường dữ liệu", "Xác định trường nào đủ dữ liệu để phân tích, trường nào cần thận trọng.", fig,
         f"{int((missing > 0).sum())}/{len(clean.columns)} cột có giá trị thiếu; "
         f"{int((missing == 100).sum())} cột thiếu toàn bộ. Biểu đồ hiển thị tối đa 12 cột thiếu nhiều nhất.",
         "Ô trống không luôn có cùng ý nghĩa: enrichment_error trống có thể đi cùng trạng thái xử lý thành công; "
         "trường total_contributors_count và last_commit_date không có quan sát nên không đủ cơ sở phân tích. "
         "Unknown/none trong features là nhãn thay thế dữ liệu thiếu, không phải ngôn ngữ hay giấy phép đã xác minh.",
         "missing = clean.isna().mean().mul(100)\n"
         "shown = missing[missing > 0].nlargest(12).sort_values()\n"
         "fig, ax = plt.subplots()\nax.barh(shown.index, shown.values)\nax.set_xlabel('Tỷ lệ thiếu (%)')",
         missing_table.sort_values("missing_pct",ascending=False), "Nguồn: github_clean.csv nguyên bản.")
    collected = pd.to_datetime(clean.collected_at, utc=True, errors="coerce")
    enriched = pd.to_datetime(clean.enrichment_collected_at, utc=True, errors="coerce") if "enrichment_collected_at" in clean else pd.Series(dtype="datetime64[ns, UTC]")
    st.markdown("#### Giới hạn độ phủ cần nêu khi trình bày")
    st.write(f"Stars thấp nhất trong mẫu là **{fmt(clean.star_count.min(),0)}**; mẫu này không đại diện cho mọi repository trên GitHub. "
             f"Dữ liệu thu thập chính ghi ngày **{collected.min():%d/%m/%Y}**. "
             + (f"Dữ liệu enrichment được bổ sung từ **{enriched.min():%d/%m/%Y}**; các trường không đồng thời hoàn toàn." if enriched.notna().any() else ""))
    with st.expander("Schema và số giá trị hợp lệ"):
        st.dataframe(pd.DataFrame({"column": clean.columns, "dtype": clean.dtypes.astype(str).values,
                                   "valid": clean.notna().sum().values}), use_container_width=True, hide_index=True)


def distribution_card(df, col, logarithmic=False):
    dsc = describe_numeric(df, [col]).iloc[0]
    x = pd.to_numeric(df[col], errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    use_log = bool(logarithmic and len(x) and (x >= 0).all() and col != "popularity")
    y = np.log1p(x) if use_log else x
    plot_q1,plot_q3 = y.quantile([.25,.75]) if len(y) else (np.nan,np.nan)
    plot_iqr=plot_q3-plot_q1
    plot_outliers=int(((y<plot_q1-1.5*plot_iqr)|(y>plot_q3+1.5*plot_iqr)).sum())
    fig = None
    if len(y):
        fig,(ax,box)=plt.subplots(1,2,figsize=(10,4),gridspec_kw={"width_ratios":[3,1]},layout="constrained")
        ax.hist(y,bins=40,color=BLUE,edgecolor="white",linewidth=.5)
        ax.set_xlabel(("log1p("+col+")") if use_log else LABELS.get(col,col)); ax.set_ylabel("Số repository")
        box.boxplot(y,patch_artist=True,boxprops={"facecolor":"#d8e5ee"},medianprops={"color":TEAL})
        box.set_xticks([1],["Phân bố"])
        for a in [ax,box]:a.spines[["top","right"]].set_visible(False);a.grid(axis="y",alpha=.15)
    skew = dsc["skew"]
    shape = ("chưa đủ quan sát hoặc biến không thay đổi" if pd.isna(skew) else
             "lệch phải" if skew>.5 else "lệch trái" if skew<-.5 else "độ lệch nhỏ theo chỉ số skewness")
    card("Hướng trung tâm, độ phân tán và hình dạng", "Kết hợp histogram và boxplot để đọc giá trị điển hình, độ trải và các điểm xa phần lớn dữ liệu.",fig,
         f"Có {fmt(len(x),0)} giá trị hợp lệ; mean={fmt(dsc['mean'])}, median={fmt(dsc['median'])}, "
         f"SD={fmt(dsc['std'])}, IQR={fmt(dsc['iqr'])}. Skewness={fmt(skew)} ({shape}); "
         f"{fmt(dsc['iqr_outliers'],0)} quan sát nằm ngoài khoảng [Q1−1,5×IQR; Q3+1,5×IQR] trên thang gốc.",
         (f"Trục vẽ dùng log1p để nén đuôi dài; boxplot trên hình có {fmt(plot_outliers,0)} điểm ngoài râu "
          "theo IQR của thang log. Con số này có thể khác cờ IQR trên thang gốc ở trên. " if use_log else "")+
         "Boxplot: hộp là 50% quan sát ở giữa, vạch trong hộp là median. Điểm ngoài râu được gắn cờ theo IQR, "
         "không tự động là lỗi dữ liệu. Nhóm có một quan sát không có SD mẫu hay hình dạng đáng tin cậy.",
         f"x = pd.to_numeric(df[{col!r}], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()\n"
         f"y = {'np.log1p(x)' if use_log else 'x'}\n"
         "fig, (ax, box) = plt.subplots(1, 2)\nax.hist(y, bins=40)\nbox.boxplot(y)\n"
         "summary = x.describe()\niqr = x.quantile(.75) - x.quantile(.25)",
         pd.DataFrame([dsc]), "Nguồn: dữ liệu đang lọc · SD/variance dùng ddof=1 · Kurtosis là excess kurtosis.")


def page_statistics(bundle, df):
    st.write("Chọn biến để đọc **hướng trung tâm → độ phân tán → hình dạng**; các số liệu được tính lại theo bộ lọc.")
    numeric = [c for c in bundle["features"].select_dtypes("number") if c != "repo_id"]
    col = st.selectbox("Biến định lượng", numeric, key="descriptive_variable", format_func=lambda c: LABELS.get(c,c))
    use_log=st.checkbox("Vẽ log1p khi biến không âm (thống kê vẫn ở đơn vị gốc)",value=False,key="descriptive_log")
    distribution_card(df,col,use_log)
    with st.expander("Bảng thống kê đầy đủ của mẫu đang lọc"):
        stats_table=describe_numeric(df,numeric)
        st.dataframe(stats_table,use_container_width=True,hide_index=True)
        st.download_button("Tải thống kê CSV",stats_table.to_csv(index=False).encode("utf-8-sig"),
                           "descriptive_filtered.csv","text/csv",key="download_descriptive")
    st.markdown("### Đối chiếu các file chuẩn hóa đã cung cấp")
    scope("Toàn mẫu của các file chuan_hoa · Không áp bộ lọc vì các file không có repo_id để nối xác thực.")
    a,b=st.columns(2)
    method=a.selectbox("Phiên bản dữ liệu",["raw","log1p","minmax","zscore","robust"],key="scaling_method")
    raw_path=bundle["root"] / "data/processed/chuan_hoa/eda_numeric_raw.csv"
    path=bundle["root"] / f"data/processed/chuan_hoa/eda_numeric_{method}.csv"
    if not raw_path.exists() or not path.exists():
        st.info("Chưa có file chuẩn hóa tương ứng; các phần EDA khác vẫn hoạt động.")
        return
    original, transformed=csv_file(raw_path),csv_file(path)
    common=[c for c in transformed.select_dtypes("number") if c in original]
    variable=b.selectbox("Biến trong file chuẩn hóa",common,key="scaling_variable")
    x=original[variable].replace([np.inf,-np.inf],np.nan).dropna()
    y=transformed[variable].replace([np.inf,-np.inf],np.nan).dropna()
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for ax,values,title,color in [(ax1,x,"raw",BLUE),(ax2,y,method,TEAL)]:
        ax.hist(values,bins=40,color=color,edgecolor="white",linewidth=.5);ax.set_title(title)
        ax.set_xlabel(variable if title=="raw" else f"{variable} · {title}");ax.set_ylabel("Số repository")
        ax.spines[["top","right"]].set_visible(False)
    card("Đổi thang đo có thay đổi hình dạng không?", "So sánh trực tiếp phân phối raw với phiên bản biến đổi của cùng biến trong các file EDA.",fig,
         f"Raw: n={fmt(len(x),0)}, median={fmt(x.median(),3)}, skew={fmt(x.skew(),3)}. "
         f"{method}: n={fmt(len(y),0)}, median={fmt(y.median(),3)}, skew={fmt(y.skew(),3)}.",
         "Trong bộ file này, 12 biến đếm được biến đổi log1p trước khi fit MinMax, StandardScaler hoặc RobustScaler. "
         "Log1p nén các giá trị lớn; phép scale tuyến tính sau đó đổi đơn vị/vị trí nhưng không tự xóa ngoại lệ hoặc làm mất độ lệch. "
         "Các file được fit toàn mẫu để EDA, không dùng trực tiếp làm đầu vào đánh giá CV/holdout.",
         "raw = pd.read_csv(ROOT / 'data/processed/chuan_hoa/eda_numeric_raw.csv')\n"
         f"scaled = pd.read_csv(ROOT / 'data/processed/chuan_hoa/eda_numeric_{method}.csv')\n"
         "fig, (a, b) = plt.subplots(1, 2)\n"
         f"a.hist(raw[{variable!r}].dropna(), bins=40)\nb.hist(scaled[{variable!r}].dropna(), bins=40)",
         pd.DataFrame({"version":["raw",method],"n":[len(x),len(y)],"median":[x.median(),y.median()],"skew":[x.skew(),y.skew()]}),
         f"Nguồn: eda_numeric_raw.csv và eda_numeric_{method}.csv; preprocessing_manifest.json.")


def page_gallery(bundle, df):
    st.write("25 biểu đồ được đối chiếu với notebook 07. Mỗi mục có mục đích, giải thích theo số liệu hiện tại và cú pháp Matplotlib.")
    families=list(dict.fromkeys(s["family"] for s in GALLERY_SPECS))
    family=st.radio("Nhóm biểu đồ",families,horizontal=True,key="gallery_family")
    specs=[s for s in GALLERY_SPECS if s["family"]==family]
    titles={s["id"]:s["title"] for s in specs}
    number=st.selectbox("Biểu đồ muốn trình bày",list(titles),format_func=lambda n:f"{n:02d}. {titles[n]}",key=f"gallery_chart_{families.index(family)}")
    a,b=st.columns(2)
    all_five=a.checkbox("Hiện cả 5 biểu đồ của nhóm",key="gallery_all")
    log_view=b.checkbox("Dùng log1p cho trục đếm lệch mạnh",key="gallery_log")
    for n in list(titles) if all_five else [number]:
        render_gallery(df,n,log_view)


def page_topics(bundle, df):
    summary=topic_summary(df)
    covered=int(df._topics.map(bool).sum())
    kpis([("Repo có topic",fmt(covered,0),"Từ danh sách JSON topic gốc."),
          ("Độ phủ topic",fmt(pct(covered,len(df)),1)+"%","Mẫu số gồm cả repo không có topic."),
          ("Chủ đề phân biệt",fmt(len(summary),0),"Một topic chỉ tính một lần trong từng repo."),
          ("Lượt gán repo–topic",fmt(summary.repositories.sum() if len(summary) else 0,0),"Một repo có thể đóng góp vào nhiều chủ đề.")])
    if len(summary):
        top_n=st.slider("Số chủ đề hiển thị",5,25,12,key="topic_top_n")
        top=summary.head(top_n).sort_values("repositories")
        fig,ax=axes((10,4.5));bars=ax.barh(top.topic,top.repositories,color=TEAL)
        ax.bar_label(bars,padding=4,fontsize=9);ax.set_xlim(0,top.repositories.max()*1.2);ax.set_xlabel("Số repository chứa topic")
        first=summary.iloc[0]
        card("Chủ đề xuất hiện nhiều nhất", "Xem chủ đề nào có độ phủ lớn trong phạm vi repository được chọn.",fig,
             f"{first.topic} xuất hiện trong {fmt(first.repositories,0)} repo ({fmt(first.coverage_pct,1)}% mẫu). "
             f"Có {fmt(len(df)-covered,0)} repo không có topic; {fmt(len(summary),0)} chủ đề phân biệt trong mẫu đang lọc.",
             "Mỗi cột đếm số repo có tag, không phải tổng số từ trong mô tả. Một repo có nhiều tag nên các tỷ lệ có thể cộng vượt 100%. "
             "Tag có độ phủ lớn không đồng nghĩa làm tăng popularity; tag do người quản lý repo tự khai báo.",
             "long = df[['repo_id', '_topics']].explode('_topics').dropna()\n"
             "long = long.drop_duplicates(['repo_id', '_topics'])\n"
             f"counts = long['_topics'].value_counts().head({top_n}).sort_values()\n"
             "fig, ax = plt.subplots()\nax.barh(counts.index, counts.values)",summary,
             "Nguồn: topics trong github_clean.csv · Đếm trực tiếp JSON, không giới hạn bởi từ vựng TF-IDF.")
        options=summary.head(40).topic.tolist()
        current=st.session_state.get("trend_topics", options[:3])
        st.session_state["trend_topics"]=[s for s in current if s in options]
        tags=st.multiselect("Chủ đề so sánh theo năm tạo (tối đa 5)",options,key="trend_topics",max_selections=5)
        if tags:
            long=topic_long(df)
            denominators=df.groupby("_created_year").size()
            if len(denominators):
                counts=(pd.crosstab(long.year,long.topic).reindex(index=denominators.index,columns=tags,fill_value=0))
                shares=counts.div(denominators,axis=0).mul(100)
                complete_years=range(int(denominators.index.min()),int(denominators.index.max())+1)
                shares=shares.reindex(complete_years)
                fig,ax=axes((10,4))
                for j,tag in enumerate(tags):ax.plot(shares.index,shares[tag],marker="o",label=tag,color=PALETTE[j])
                ax.set_xlabel("Năm tạo repository");ax.set_ylabel("Repo có topic / repo trong năm (%)")
                ax.set_xticks(list(complete_years));ax.legend(frameon=False)
                first_tag=tags[0];valid=shares[first_tag].dropna()
                reading=(f"Với {first_tag}, độ phủ là {fmt(valid.iloc[0],1)}% ở cohort {int(valid.index[0])} "
                         f"và {fmt(valid.iloc[-1],1)}% ở cohort {int(valid.index[-1])}; "
                         f"chênh {fmt(valid.iloc[-1]-valid.iloc[0],1)} điểm phần trăm." if len(valid)>1 else
                         "Phạm vi đang chọn chỉ có một cohort năm; chưa thể so sánh giữa các năm.")
                card("Độ phủ chủ đề giữa các nhóm năm tạo", "So sánh cơ cấu chủ đề giữa các cohort, đã điều chỉnh theo số repo trong từng năm.",fig,reading,
                     "Mẫu số mỗi điểm là toàn bộ repo đang lọc được tạo trong năm đó, kể cả repo không có topic. "
                     "Đây là thông tin topic tại lúc thu thập của các cohort khác nhau, không phải lịch sử tag hay tốc độ tăng trưởng GitHub. "
                     "Năm đầu/cuối có thể không đủ 12 tháng; quy mô cohort nhỏ làm tỷ lệ dao động mạnh.",
                     "long = df[['repo_id', '_topics', '_created_year']].explode('_topics').dropna()\n"
                     "denominator = df.groupby('_created_year').size()\n"
                     f"tags = {tags!r}\n"
                     "counts = pd.crosstab(long['_created_year'], long['_topics'])\n"
                     "counts = counts.reindex(index=denominator.index, columns=tags, fill_value=0)\n"
                     "share = counts.div(denominator, axis=0) * 100\n"
                     "share = share.reindex(range(int(share.index.min()), int(share.index.max()) + 1))\n"
                     "fig, ax = plt.subplots()\nfor tag in tags:\n    ax.plot(share.index, share[tag], marker='o', label=tag)\nax.legend()",
                     shares.rename_axis("creation_year").reset_index().merge(denominators.rename("n_cohort"),left_on="creation_year",right_index=True,how="left"),
                     "Nguồn: topics và created_at từ clean · Bộ lọc hiện tại · Tỷ lệ theo repo, không phải TF-IDF.")
    else:
        st.info("Không có topic hợp lệ trong mẫu đang lọc. Hãy đặt lại bộ lọc hoặc chọn phạm vi khác.")
    st.markdown("### Đối chiếu văn bản đã mã hóa")
    scope("Các ma trận TF-IDF/One-hot là dữ liệu toàn mẫu · Chỉ phân tích theo cột; không ghép hàng với target vì thiếu khóa dòng.")
    kind=st.selectbox("Nguồn mã hóa",["topics","languages","description","onehot"],key="sparse_kind")
    p=bundle["root"] / "data/processed/chuyen_doi_phan_loai"
    signature=tuple((q.name,q.stat().st_mtime_ns,q.stat().st_size) for q in p.glob("*")) if p.exists() else ()
    try:
        sparse_info=sparse_summary(str(bundle["root"]),kind,signature)
    except (FileNotFoundError,ValueError) as exc:
        st.info(f"Không đọc được phần mã hóa: {exc}");return
    table=sparse_info["table"];shown=table.head(12).sort_values("nonzero_documents")
    fig,ax=axes((10,4.5));ax.barh(shown.token,shown.nonzero_documents,color=BLUE)
    ax.set_xlabel("Số dòng vector có đặc trưng khác 0")
    stem="onehot_primary_language" if kind=="onehot" else "tfidf_"+kind
    names_file="feature_names.csv" if kind=="onehot" else stem+"_features.csv"
    card(f"Độ phủ đặc trưng mã hóa · {kind}", "Đọc số tài liệu có từng đặc trưng, đồng thời kiểm tra các vector rỗng.",fig,
         f"Ma trận có {fmt(sparse_info['rows'],0)} dòng × {fmt(sparse_info['cols'],0)} đặc trưng; "
         f"{fmt(sparse_info['empty_rows'],0)} dòng không có giá trị khác 0 "
         f"({fmt(pct(sparse_info['empty_rows'],sparse_info['rows']),1)}%). "
         f"Đặc trưng {table.iloc[0].token} xuất hiện trong {fmt(table.iloc[0].nonzero_documents,0)} dòng.",
         "Giá trị vẽ là số tài liệu có đặc trưng khác 0, không phải tổng trọng số TF-IDF. "
         "Vector rỗng có thể do từ bị loại bởi min_df/max_features hoặc văn bản không có từ được giữ lại; "
         "không được đồng nhất với trường gốc bị thiếu. Languages mã hóa là danh sách các ngôn ngữ, khác ngôn ngữ chính.",
         "from scipy import sparse\n"
         f"matrix = sparse.load_npz(ENCODE_DIR / '{stem}.npz')\n"
         f"names = pd.read_csv(ENCODE_DIR / '{names_file}').iloc[:, 0]\n"
         "counts = np.asarray((matrix != 0).sum(axis=0)).ravel()\n"
         "top = pd.Series(counts, index=names).nlargest(12).sort_values()\n"
         "fig, ax = plt.subplots()\nax.barh(top.index, top.values)",table,
         f"Nguồn: {stem}.npz và {names_file} · Toàn bộ dữ liệu ma trận.")


def page_correlation(bundle, df):
    numeric=[c for c in bundle["features"].select_dtypes("number") if c not in ["repo_id","popularity"]]
    result=correlation_table(df,numeric)
    method=st.radio("Hệ số để xếp thứ tự",["spearman","pearson"],horizontal=True,key="correlation_method")
    valid=result.dropna(subset=[method]).copy()
    if valid.empty:
        st.info("Cần ít nhất 3 cặp quan sát và có biến thiên ở cả hai biến để hiển thị tương quan.")
        return
    valid["strength"]=valid[method].abs()
    shown=valid.nlargest(12,"strength").sort_values(method)
    fig,ax=axes((10,5));ax.barh(shown.variable,shown[method],color=[TEAL if x>=0 else "#91756a" for x in shown[method]])
    ax.axvline(0,color="#64748b",lw=.8);ax.set_xlim(-1,1);ax.set_xlabel(method.title()+" với popularity")
    best=valid.loc[valid.strength.idxmax()]
    card("Những biến liên hệ mạnh nhất với popularity", "Xếp theo trị tuyệt đối của hệ số để đọc cả liên hệ thuận và nghịch.",fig,
         f"Trong các biến được xét, {best.variable} có |{method}| lớn nhất: "
         f"{fmt(best[method],3)}, từ {fmt(best['n'],0)} cặp quan sát hợp lệ. "
         f"Số mẫu theo cặp dao động {fmt(result.n.min(),0)}–{fmt(result.n.max(),0)} do dữ liệu thiếu.",
         "Pearson đo liên hệ tuyến tính; Spearman đo liên hệ theo thứ hạng. Dấu của hệ số cho biết chiều liên hệ. "
         "Không dùng repo_id; stars/forks được loại khỏi danh sách đặc trưng vì là thành phần của target. "
         "Tương quan không chứng minh nhân quả; một số biến có quan hệ công thức như commit_rate_90d = commits_last_90_days / 90.",
         f"columns = {numeric!r}\n"
         "rows = []\nfor column in columns:\n"
         "    pairs = df[[column, 'popularity']].replace([np.inf, -np.inf], np.nan).dropna()\n"
         "    ok = len(pairs) >= 3 and pairs[column].nunique() > 1 and pairs['popularity'].nunique() > 1\n"
         f"    r = pairs[column].corr(pairs['popularity'], method={method!r}) if ok else np.nan\n"
         "    rows.append((column, len(pairs), r))\n"
         "scores = pd.DataFrame(rows, columns=['variable', 'n', 'r']).dropna()\n"
         "top = scores.loc[scores.r.abs().nlargest(12).index].sort_values('r')\n"
         "fig, ax = plt.subplots()\nax.barh(top.variable, top.r)",result,
         "Nguồn: github_features.csv · Bộ lọc hiện tại · Loại thiếu theo từng cặp; không điền 0.")
    options=["popularity",*numeric]
    default=[c for c in ["popularity","subscribers_count","commits_last_90_days","repo_age_days","num_topics","size_kb"] if c in options]
    selected=st.multiselect("Biến trong ma trận tương quan (tối đa 10)",options,default=default,max_selections=10,key="heatmap_columns")
    if len(selected)>=2:
        corr=df[selected].replace([np.inf,-np.inf],np.nan).corr(method=method,min_periods=3)
        fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
        im=ax.imshow(np.ma.masked_invalid(corr.to_numpy()),cmap="RdBu_r",vmin=-1,vmax=1)
        ax.set_xticks(range(len(selected)),selected,rotation=45,ha="right");ax.set_yticks(range(len(selected)),selected)
        for i in range(len(selected)):
            for j in range(len(selected)):
                value=corr.iloc[i,j]
                ax.text(j,i,"—" if pd.isna(value) else f"{value:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(value)>.55 else INK)
        fig.colorbar(im,ax=ax,label=method)
        upper=corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool)).stack()
        if len(upper):
            pair=upper.abs().idxmax();reading=f"Cặp có |hệ số| lớn nhất ngoài đường chéo: {pair[0]} và {pair[1]}, r={fmt(upper.loc[pair],3)}."
        else:reading="Chưa có cặp biến đủ biến thiên để xác định hệ số."
        card("Ma trận liên hệ giữa các biến", "Nhìn đồng thời mối liên hệ và các biến có thể trùng lặp thông tin.",fig,reading,
             "Màu đỏ thể hiện hệ số dương, xanh thể hiện hệ số âm; cường độ màu phản ánh trị tuyệt đối. "
             "Đường chéo là tương quan của biến với chính nó. Ô trống là hệ số không xác định, không phải hệ số bằng 0.",
             f"columns = {selected!r}\n"
             f"corr = df[columns].replace([np.inf, -np.inf], np.nan).corr(method={method!r}, min_periods=3)\n"
             "fig, ax = plt.subplots()\nim = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')\n"
             "ax.set_xticks(range(len(columns)), columns, rotation=45)\nax.set_yticks(range(len(columns)), columns)\nfig.colorbar(im, ax=ax)",
             corr.rename_axis("variable").reset_index(),"Nguồn: dữ liệu đang lọc · n thay đổi theo từng cặp.")
    else:
        st.info("Chọn ít nhất hai biến để xem ma trận.")


def page_groups(bundle, df):
    section=st.radio("Nội dung phân tích nhóm",["ANOVA","Gom nhóm K-means"],horizontal=True,key="group_section")
    if section=="ANOVA":
        st.write("So sánh mean popularity giữa các nhóm. Khi thay bộ lọc, nhóm và kết quả kiểm định được tính lại.")
        a,b=st.columns(2)
        group_col=a.selectbox("Biến chia nhóm",["primary_language","license_key","has_issues","has_wiki","readme_present"],format_func=lambda c:LABELS.get(c,c),key="anova_group")
        top_n=b.slider("Số nhóm nhiều repo nhất",2,10,5,key="anova_top_n")
        result=compute_anova(df,group_col,top_n)
        st.dataframe(result["groups"],use_container_width=True,hide_index=True)
        if result["skipped"]:st.caption("Bỏ nhóm có ít hơn 2 quan sát: "+", ".join(result["skipped"]))
        if result["status"]!="ok":
            st.info(result["reason"]);return
        groups=result["groups"]
        kpis([("F cổ điển",fmt(result["F"],3),"So sánh biến thiên giữa/ trong nhóm."),
              ("p cổ điển",f"{result['p']:.3g}","Cần đọc cùng giả định và kích thước hiệu ứng."),
              ("Eta squared",fmt(result["eta_squared"]*100,2)+"%","Tỷ phần biến thiên thuộc khác biệt mean giữa các nhóm trong mẫu kiểm định."),
              ("Repo trong kiểm định",fmt(result["n"],0),"Chỉ gồm các nhóm đủ điều kiện hiển thị.")])
        fig,ax=axes((10,4.5));ax.boxplot(result["samples"],patch_artist=True,
                        boxprops={"facecolor":"#d9e5ee"},medianprops={"color":TEAL},showmeans=True)
        ax.set_xticks(range(1,len(groups)+1),groups.group.tolist())
        ax.set_ylabel("Popularity");ax.set_xlabel(LABELS.get(group_col,group_col));ax.tick_params(axis="x",rotation=25)
        uncertain_variance=not np.isfinite(result["Levene_p"]) or result["Levene_p"] < .05
        preferred_p=result["Welch_p"] if uncertain_variance else result["p"]
        method="Welch ANOVA" if uncertain_variance else "ANOVA cổ điển"
        conclusion=("có bằng chứng về khác biệt mean của ít nhất một nhóm ở mức α=0,05" if np.isfinite(preferred_p) and preferred_p<.05 else
                    "chưa đủ bằng chứng bác bỏ giả thuyết các mean bằng nhau ở mức α=0,05" if np.isfinite(preferred_p) else
                    "không thể kết luận do kiểm định không xác định")
        card("Phân bố popularity giữa các nhóm", "Đọc độ chồng lấn, giá trị trung tâm và độ trải trước khi kết luận từ p-value.",fig,
             f"{len(groups)} nhóm gồm {fmt(result['n'],0)} repo; mean cao nhất trong nhóm hiển thị là "
             f"{groups.loc[groups['mean'].idxmax(),'group']} ({fmt(groups['mean'].max(),3)}). "
             f"Theo {method}, {conclusion}. Eta²={fmt(result['eta_squared'],4)} "
             f"tương đương {fmt(result['eta_squared']*100,2)}% biến thiên trong tập nhóm đang kiểm định.",
             f"Levene (center=median) p={result['Levene_p']:.3g}: "
             + ("có dấu hiệu phương sai không đồng đều hoặc không đánh giá được, nên ưu tiên Welch khi xác định. " if uncertain_variance else
                "chưa bác bỏ phương sai bằng nhau; điều này không chứng minh giả định đúng. ")+
             "Quan sát có thể phụ thuộc nếu cùng owner; tính chuẩn của phần dư chưa được xác nhận. "
             "Ý nghĩa thống kê không đồng nghĩa hiệu ứng lớn, không cho biết mọi cặp nhóm khác nhau và không chứng minh nhân quả. "
             "Unknown là nhóm thiếu ngôn ngữ; chưa thực hiện kiểm định hậu nghiệm.",
             f"column = {group_col!r}\n"
             "valid = df[[column, 'popularity']].replace([np.inf, -np.inf], np.nan).dropna()\n"
             f"names = valid[column].value_counts().head({top_n}).index\n"
             "groups = [valid.loc[valid[column].eq(g), 'popularity'] for g in names]\n"
             "groups = [g for g in groups if len(g) >= 2]\n"
             "# Minh họa ANOVA cổ điển; hàm đầy đủ có Welch ở mục bên dưới.\n"
             "F, p = stats.f_oneway(*groups)\nW, levene_p = stats.levene(*groups, center='median')\n"
             "fig, ax = plt.subplots()\nax.boxplot(groups, showmeans=True)\nax.set_ylabel('Popularity')",
             groups,"Nguồn: popularity trong features · Chọn nhóm theo số lượng, không theo p-value.")
        extra=pd.DataFrame([{"Kiểm định":"ANOVA cổ điển","Statistic":result["F"],"p":result["p"]},
                            {"Kiểm định":"Welch ANOVA","Statistic":result["Welch_F"],"p":result["Welch_p"]},
                            {"Kiểm định":"Levene (median)","Statistic":np.nan,"p":result["Levene_p"]},
                            {"Kiểm định":"Kruskal-Wallis","Statistic":np.nan,"p":result["Kruskal_p"]}])
        st.dataframe(extra,use_container_width=True,hide_index=True)
        st.caption("Kruskal-Wallis kiểm tra khác biệt phân phối/thứ hạng; không diễn giải trực tiếp là kiểm định bằng nhau của mean. "
                   "Welch không yêu cầu phương sai bằng nhau, nhưng vẫn cần cân nhắc độc lập và phân phối dữ liệu.")
        with st.expander("Mã kiểm định thực tế · ANOVA, Welch, Levene và eta²"):
            st.caption("Hàm đang được ứng dụng sử dụng; công thức Welch được tính trực tiếp để tương thích SciPy cũ.")
            st.code(inspect.getsource(compute_anova),language="python")
    else:
        which=st.radio("Phạm vi gom nhóm",["Toàn bộ dữ liệu","Mẫu đang lọc"],horizontal=True,key="cluster_scope")
        frame=bundle["data"] if which=="Toàn bộ dữ liệu" else df
        scope(f"Gom nhóm: {which.lower()} · Target popularity chỉ dùng mô tả cụm, không dùng để fit K-means.")
        with st.spinner("Đang đánh giá các số cụm và tính PCA…"):
            result=compute_clustering(frame[[*CLUSTER_COLS,"popularity"]])
        if result["status"]!="ok":st.info(result["reason"]);return
        scores=result["selection"];best=result["k"];score=scores.loc[scores.k.eq(best),"silhouette"].iloc[0]
        fig,(a,b)=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
        a.plot(scores.k,scores.inertia,marker="o",color=BLUE);a.set(xlabel="K",ylabel="Inertia")
        b.plot(scores.k,scores.silhouette,marker="o",color=TEAL);b.set(xlabel="K",ylabel="Silhouette (mẫu tối đa 2.000)")
        for ax in [a,b]:ax.set_xticks(scores.k);ax.spines[["top","right"]].set_visible(False)
        card("Chọn số cụm từ các phương án đã thử", "Kết hợp độ chặt của cụm với silhouette để chọn phương án thăm dò.",fig,
             f"K={best} có silhouette lớn nhất ({fmt(score,3)}) trong K={int(scores.k.min())}–{int(scores.k.max())}; "
             f"có {fmt(result['n'],0)} repo hợp lệ dùng fit.",
             "Inertia thường giảm khi tăng K nên không thể chọn chỉ bằng giá trị thấp nhất. "
             "Silhouette phản ánh độ tách tương đối giữa các cụm; phương án được chọn chỉ tốt nhất trong các K đã thử. "
             "Các biến tuổi repo, số topics, commit 90 ngày và size được log1p rồi StandardScaler để hạn chế chênh lệch đơn vị.",
             f"columns = {CLUSTER_COLS!r}\n"
             "x = frame[columns].replace([np.inf, -np.inf], np.nan).dropna()\n"
             "x = x.loc[(x >= 0).all(axis=1)]\n"
             "z = StandardScaler().fit_transform(np.log1p(x))\n"
             "upper = min(6, len(x.drop_duplicates()) - 1, len(x) - 1)\n"
             "scores = []\nfor k in range(2, upper + 1):\n"
             "    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(z)\n"
             "    s = silhouette_score(z, model.labels_, sample_size=min(2000, len(z)), random_state=42)\n"
             "    scores.append((k, model.inertia_, s))\n"
             "selection = pd.DataFrame(scores, columns=['k', 'inertia', 'silhouette'])\n"
             "fig, (a, b) = plt.subplots(1, 2)\na.plot(selection.k, selection.inertia, marker='o')\n"
             "b.plot(selection.k, selection.silhouette, marker='o')",scores,
             f"Nguồn: github_features.csv · {which} · Seed 42, n_init=10; kết quả được cache theo dữ liệu.")
        fig,ax=axes((10,4.7))
        for c in range(best):
            mask=result["labels"]==c;xy=result["xy"][mask]
            ax.scatter(xy[:,0],xy[:,1],s=8,alpha=.3,color=PALETTE[c],label=f"Cụm {c} (n={mask.sum():,})",rasterized=True)
        ax.set_xlabel("PC1");ax.set_ylabel("PC2");ax.legend(frameon=False,markerscale=2)
        profiles=result["profiles"]
        card("Hình chiếu PCA của các cụm", "Quan sát các cụm trên hai trục tổng hợp; đối chiếu đặc điểm gốc ở bảng phía dưới.",fig,
             f"Hai thành phần PCA giữ {fmt(result['variance']*100,1)}% phương sai của dữ liệu đã chuẩn hóa. "
             f"Quy mô cụm nhỏ nhất/lớn nhất: {fmt(profiles.n.min(),0)}/{fmt(profiles.n.max(),0)} repo.",
             "Màu chỉ là nhãn cụm, không phải nhãn tốt/xấu. K-means chạy trên bốn đặc trưng đã biến đổi; "
             "PCA chỉ để hiển thị nên khoảng cách trên hình không giữ toàn bộ khoảng cách bốn chiều. "
             "Median popularity được bổ sung sau fit để mô tả, không được dùng tạo cụm.",
             f"best_k = {best}\n"
             "model = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(z)\n"
             "xy = PCA(n_components=2).fit_transform(z)\n"
             "fig, ax = plt.subplots()\nax.scatter(xy[:, 0], xy[:, 1], c=model.labels_, s=8, alpha=.3)\n"
             "ax.set_xlabel('PC1')\nax.set_ylabel('PC2')",profiles,f"Nguồn: mô hình vừa tính trong phạm vi {which.lower()}.")


def page_conclusions(bundle, df):
    st.markdown("### Những điểm có thể trình bày từ phạm vi hiện tại")
    if len(df):
        st.write(f"Mẫu đang xem có **{fmt(len(df),0)} repository**; median popularity **{fmt(df.popularity.median(),3)}**. "
                 f"**{fmt(pct(df._topics.map(bool).sum(),len(df)),1)}%** repository có ít nhất một topic.")
        cols=[c for c in bundle["features"].select_dtypes("number") if c not in ["repo_id","popularity"]]
        corr=correlation_table(df,cols).dropna(subset=["spearman"])
        if len(corr):
            strongest=corr.loc[corr.spearman.abs().idxmax()]
            st.write(f"Trong các đặc trưng đã xét, **{strongest.variable}** có Spearman lớn nhất về trị tuyệt đối với popularity: "
                     f"**{fmt(strongest.spearman,3)}** trên **{fmt(strongest['n'],0)}** cặp quan sát.")
    st.markdown("### Những giới hạn cần giải thích")
    st.markdown("- Mẫu thu thập có điều kiện lựa chọn; kết luận áp dụng cho mẫu này, không tự động suy rộng toàn GitHub.\n"
                "- Target dựa trên thứ hạng stars/forks. Không dùng hai thành phần này như bằng chứng độc lập giải thích target.\n"
                "- Dữ liệu chính và enrichment có thời điểm khác nhau; đây không phải dữ liệu theo dõi cùng repo qua nhiều thời điểm.\n"
                "- Đường theo năm và độ phủ topic theo năm là so sánh cohort, không đo tốc độ tăng trưởng.\n"
                "- Tương quan và ANOVA mô tả liên hệ; chưa kiểm soát yếu tố gây nhiễu, phụ thuộc theo owner hoặc lựa chọn mẫu.\n"
                "- Các file chuẩn hóa và sparse cung cấp sẵn không có khóa dòng; không tự ghép theo vị trí với target.\n"
                "- 25 biểu đồ ở đây giữ nội dung notebook 07; số lượng biểu đồ không đồng nghĩa 25 loại hình vẽ khác nhau.")
    with st.expander("Báo cáo tổng hợp đã lưu từ notebook"):
        st.caption("Báo cáo dưới đây thuộc toàn bộ dữ liệu của lần chạy notebook; không được viết lại theo bộ lọc.")
        p=bundle["root"] / "outputs/reports/REPORT.md"
        if p.exists():st.markdown(p.read_text(encoding="utf-8"))
        else:st.info("Chưa có REPORT.md. Các phân tích trực tiếp vẫn dùng dữ liệu hiện tại.")
    with st.expander("Nguồn phương pháp và cú pháp"):
        st.markdown("- [Matplotlib — Axes API](https://matplotlib.org/stable/api/axes_api.html)\n"
                    "- [SciPy — ANOVA một yếu tố và Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)\n"
                    "- [scikit-learn — KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)\n"
                    "- [Lucide — SVG icons](https://lucide.dev/guide/packages/lucide-static)\n"
                    "- Nguồn nội bộ: notebook 00–09, feature_manifest.json và preprocessing_manifest.json.")


def main():
    st.set_page_config(page_title="GitHub Analytics · IE313",layout="wide",initial_sidebar_state="expanded")
    show_css()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"semibold",
                         "axes.labelcolor":INK,"text.color":INK,"xtick.color":"#475569","ytick.color":"#475569",
                         "figure.facecolor":"white","axes.facecolor":"white","savefig.dpi":120})
    try:
        root=find_root()
        bundle=cached_bundle(str(root),source_signature(root))
    except (FileNotFoundError,ValueError,KeyError,pd.errors.ParserError) as exc:
        st.error(f"Không đọc được bộ dữ liệu: {exc}")
        st.code("analysis/\n  dashboard/app.py\n  data/processed/github_clean.csv\n  data/processed/github_features.csv\n  data/raw/github_repos_chua_chuan_hoa_raw.csv",language="text")
        st.stop()
    df=sidebar(bundle["data"])
    st.markdown('<div class="eyebrow">IE313 / EXPLORATORY DATA ANALYSIS</div>',unsafe_allow_html=True)
    st.markdown(f'<div class="hero"><div class="hero-mark">{icon("chart",30)}</div>'
                '<div><h1 style="margin:0;padding:0">GitHub Repository Analytics</h1></div></div>',unsafe_allow_html=True)
    st.caption("Hiểu dữ liệu, đọc biểu đồ và giải thích các yếu tố liên quan đến mức độ phổ biến của repository.")
    render_report_download(root)
    page=st.radio("Điều hướng",NAV_ITEMS,horizontal=True,label_visibility="collapsed",key="page")
    scope(f"Đang chọn {fmt(len(df),0)} / {fmt(len(bundle['data']),0)} repository · "
          "Biểu đồ, thống kê và tương quan tính theo bộ lọc; các phần toàn mẫu luôn có ghi chú riêng.")
    if df.empty:
        st.warning("Không có repository khớp bộ lọc. Bạn vẫn có thể sửa lựa chọn ở thanh bên; các phần ghi Toàn mẫu vẫn hiển thị.")
    handlers={"Tổng quan":page_overview,"Chất lượng":page_quality,"Thống kê & chuẩn hóa":page_statistics,
              "25 biểu đồ":page_gallery,"Chủ đề & văn bản":page_topics,"Tương quan":page_correlation,
              "Gom nhóm & ANOVA":page_groups,"Kết luận":page_conclusions}
    handlers[page](bundle,df)
    st.divider()
    st.caption(f"IE313 · Dashboard {APP_VERSION} · Dữ liệu đọc từ project analysis · Matplotlib / Streamlit · Icon Lucide đơn sắc")


if __name__ == "__main__":
    main()
