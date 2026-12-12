"""Tạo báo cáo EDA Word từ dữ liệu hiện có; chạy: python generate_eda_report.py.

Không phụ thuộc thư mục terminal, không tải mạng và không sửa dữ liệu nguồn.
Các hàm tính/vẽ dùng chung với Dashboard để số liệu và chú giải nhất quán.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
import textwrap
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import XmlPart
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "outputs/reports"
TABLES = ROOT / "outputs/tables/report"
FIGURES = ROOT / "outputs/figures/report"
BLUE, TEAL, GRAY = "#365b7d", "#438780", "#64748b"
FONT = "Times New Roman"


def load_dashboard():
    spec = importlib.util.spec_from_file_location("eda_dashboard_shared", ROOT / "dashboard/app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def number(value, digits=2):
    if value is None or pd.isna(value):
        return "—"
    if not np.isfinite(float(value)):
        return str(value)
    return f"{float(value):,.{digits}f}".translate(str.maketrans({",": ".", ".": ","}))


def integer(value):
    return number(value, 0)


def vietnamese_chart_text(text):
    """Đồng nhất số trong diễn giải; giữ nguyên cú pháp Python ở khối code."""
    pattern = r"(?<![A-Za-z_\d])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+\.\d+)(?![A-Za-z_\d])"
    return re.sub(pattern, lambda m: m.group(0).translate(str.maketrans({",": ".", ".": ","})), text)


def pvalue(value):
    return f"{value:.3e}".replace(".", ",") if value < .001 else number(value, 4)


def serial(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def write_csv(frame, name):
    frame.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")


def compute(app):
    b = app.read_bundle(ROOT)
    d, c, f, raw = (b[x] for x in ("data", "clean", "features", "raw"))
    m = b["manifest"]
    n = len(d)
    if not n or raw.empty:
        raise ValueError("Báo cáo cần dữ liệu raw, clean và features không rỗng.")
    overview = pd.DataFrame([
        {"stage": key, "rows": len(frame), "columns": len(frame.columns),
         "unique_ids": frame.repo_id.nunique(), "duplicate_ids": int(frame.repo_id.duplicated().sum()),
         "missing_cells": int(frame.isna().sum().sum()),
         "missing_pct": 100 * frame.isna().sum().sum() / frame.size}
        for key, frame in [("raw", raw), ("clean", c), ("features", f)]])
    columns = [*m["spec"]["count_cols"], *m["spec"]["num_cols"], *m["spec"]["bool_cols"]]
    columns = list(dict.fromkeys(x for x in columns if x in d))
    desc = app.describe_numeric(d, ["popularity", "star_count", "forks_count", *columns])
    # Mốt có thể không duy nhất: lưu toàn bộ số lượng mốt, chỉ hiển thị vài giá trị đầu.
    modes = []
    for col in desc.variable:
        vc = pd.to_numeric(d[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().value_counts()
        vals = sorted(vc.index[vc.eq(vc.max())].tolist()) if len(vc) else []
        modes.append({"variable": col, "mode_count": len(vals), "mode_frequency": int(vc.max()) if len(vc) else 0,
                      "mode_values_preview": "; ".join(number(v, 4) for v in vals[:6]),
                      "zeros": int(d[col].eq(0).sum())})
    desc = desc.merge(pd.DataFrame(modes), on="variable", validate="one_to_one")
    corr = app.correlation_table(d, columns)
    corr = corr.assign(abs_spearman=corr.spearman.abs()).sort_values("abs_spearman", ascending=False).drop(columns="abs_spearman")
    topics = app.topic_summary(d)
    long = app.topic_long(d)
    cohorts = d.groupby("_created_year").agg(n=("repo_id", "size"), mean_popularity=("popularity", "mean"),
        median_popularity=("popularity", "median"), median_stars=("star_count", "median")).reset_index().rename(columns={"_created_year": "year"})
    cohorts.year = cohorts.year.astype(int)
    top_topics = topics.topic.head(5).tolist()
    cohort_den = cohorts.set_index("year").n
    tc = (long[long.topic.isin(top_topics)].groupby(["year", "topic"]).repo_id.nunique()
          .unstack(fill_value=0).reindex(index=cohort_den.index, columns=top_topics, fill_value=0))
    topic_cov = tc.div(cohort_den, axis=0) * 100
    a = app.compute_anova(d)
    cluster = app.compute_clustering(d)
    if a["status"] != "ok" or cluster["status"] != "ok":
        raise ValueError("Không đủ dữ liệu hợp lệ để tạo các mục ANOVA/gom nhóm của báo cáo này.")
    scales, scale_rows = {}, []
    for kind in ("raw", "log1p", "minmax", "zscore", "robust"):
        frame = pd.read_csv(ROOT / f"data/processed/chuan_hoa/eda_numeric_{kind}.csv", encoding="utf-8-sig")
        scales[kind] = frame
        v = frame.size_kb.dropna()
        q1, q3 = v.quantile([.25, .75]); iqr = q3-q1
        scale_rows.append({"version": kind, "rows": len(frame), "columns": len(frame.columns),
            "median": v.median(), "sd": v.std(ddof=1), "skewness": v.skew(),
            "iqr_outliers": int(((v < q1-1.5*iqr) | (v > q3+1.5*iqr)).sum())})
    scale_table = pd.DataFrame(scale_rows)
    count_cols = m["spec"]["count_cols"]
    num = scales["raw"][count_cols].copy()
    base = np.log1p(num.fillna(num.median()))
    expected = {"log1p": base.to_numpy(), "minmax": MinMaxScaler().fit_transform(base),
                "zscore": StandardScaler().fit_transform(base), "robust": RobustScaler().fit_transform(base)}
    scaling_errors = {k: float(np.max(np.abs(v-scales[k][count_cols].to_numpy()))) for k, v in expected.items()}
    sp = {kind: app.sparse_summary(str(ROOT), kind, "report") for kind in ("topics", "languages", "description", "onehot")}
    sp_table = pd.DataFrame([{"encoding": k, "rows": v["rows"], "columns": v["cols"], "zero_rows": v["empty_rows"],
                              "zero_pct": 100*v["empty_rows"]/v["rows"]} for k,v in sp.items()])
    owners = c.owner.value_counts()
    times = {col: pd.to_datetime(c[col], utc=True, errors="coerce") for col in
             ["created_at", "pushed_at", "updated_at", "collected_at", "enrichment_collected_at"]}
    reconstructed = (c.star_count.rank(pct=True, method="average")+c.forks_count.rank(pct=True, method="average"))/2
    metrics = {
        "generated_at": datetime.now(timezone(timedelta(hours=7))).isoformat(),
        "n_raw": len(raw), "n": n, "retention_pct": 100*n/len(raw),
        "removed_ids": len(set(raw.repo_id)-set(c.repo_id)),
        "target_max_error": float((reconstructed-c.popularity).abs().max()),
        "topic_covered": int(d._topics.map(bool).sum()), "topic_unique": len(topics), "topic_assignments": len(long),
        "owners": len(owners), "multi_owners": int(owners.gt(1).sum()), "multi_owner_repos": int(owners[owners.gt(1)].sum()),
        "snapshot": str(times["collected_at"].min()),
        "enrichment_delay_min_days": float(((times["enrichment_collected_at"]-times["collected_at"]).dt.total_seconds()/86400).min()),
        "enrichment_delay_max_days": float(((times["enrichment_collected_at"]-times["collected_at"]).dt.total_seconds()/86400).max()),
        "push_after_snapshot": int((times["pushed_at"] > times["collected_at"]).sum()),
        "update_after_snapshot": int((times["updated_at"] > times["collected_at"]).sum()),
        "scaling_reconstruction_max_errors": scaling_errors,
        "anova": {k: v for k, v in a.items() if k not in ("samples", "groups")},
        "cluster_k": cluster["k"], "cluster_silhouette": float(cluster["selection"].set_index("k").loc[cluster["k"], "silhouette"]),
        "cluster_pca_variance": cluster["variance"],
        "sources": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in sorted((ROOT/"data").rglob("*")) if p.is_file() and p.suffix in (".csv", ".json", ".npz")],
    }
    for name, frame in [("overview", overview), ("descriptive", desc), ("correlation", corr), ("topics", topics),
                        ("cohorts", cohorts), ("topic_cohort_coverage", topic_cov.reset_index()),
                        ("anova_groups", a["groups"]), ("scaling", scale_table), ("sparse_coverage", sp_table),
                        ("cluster_selection", cluster["selection"]), ("cluster_profiles", cluster["profiles"])]:
        write_csv(frame, name)
    for kind, value in sp.items():
        write_csv(value["table"], f"tokens_{kind}")
    (REPORTS / "report_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=serial), encoding="utf-8")
    return dict(bundle=b, d=d, c=c, f=f, raw=raw, overview=overview, desc=desc, corr=corr, topics=topics, long=long,
                cohorts=cohorts, topic_cov=topic_cov, anova=a, cluster=cluster, scales=scales, scale_table=scale_table,
                sparse=sp, sp_table=sp_table, metrics=metrics, times=times)


class Report:
    def __init__(self):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
        sec.header_distance = sec.footer_distance = Inches(.4)
        normal = self.doc.styles["Normal"]
        normal.font.name = FONT; normal.font.size = Pt(12)
        normal.paragraph_format.line_spacing = 1.1
        normal.paragraph_format.space_before = Pt(0); normal.paragraph_format.space_after = Pt(6)
        for style in ("Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3", "Caption"):
            s = self.doc.styles[style]; s.font.name = FONT; s.font.color.rgb = RGBColor.from_string("111827")
            s.paragraph_format.space_before = Pt(9); s.paragraph_format.space_after = Pt(6)
        self.doc.styles["Title"].font.size = Pt(19)
        self.doc.styles["Heading 1"].font.size = Pt(15)
        self.doc.styles["Heading 2"].font.size = Pt(13)
        self.doc.styles["Heading 3"].font.size = Pt(12)
        self.doc.styles["Caption"].font.size = Pt(10)
        code_style = self.doc.styles.add_style("EDA Code", WD_STYLE_TYPE.PARAGRAPH)
        code_style.base_style = normal
        code_style.font.name = "Courier New"
        code_style.font.size = Pt(9)
        code_style.paragraph_format.space_before = Pt(0)
        code_style.paragraph_format.space_after = Pt(0)
        code_style.paragraph_format.line_spacing = 1.0
        for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3", "Caption"):
            rpr = self.doc.styles[name].element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is not None:
                for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme", "csTheme"):
                    fonts.attrib.pop(qn("w:"+attr), None)
                fonts.set(qn("w:eastAsia"), FONT); fonts.set(qn("w:cs"), FONT)
        header = sec.header.paragraphs[0]
        header.add_run("IE313  |  PHÂN TÍCH THĂM DÒ DỮ LIỆU").font.size = Pt(9)
        footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        footer.add_run("GitHub Repository • ").font.size = Pt(9)
        field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)
        self.doc.core_properties.title = "Báo cáo EDA: Mức độ phổ biến của GitHub Repository"
        self.doc.core_properties.subject = "IE313 — thống kê mô tả, Matplotlib, topic, tương quan, K-means và ANOVA"
        self.doc.core_properties.author = "Nhóm thực hiện đồ án IE313"
        self.doc.core_properties.keywords = "EDA, GitHub, Matplotlib, Streamlit, ANOVA, K-means"
        self.figure_no = 0
        self.table_no = 0
        self.catalog = []
        self.notes = parse_xml(f'<w:footnotes {nsdecls("w")}/>')
        for nid, typ in [(-1,"separator"), (0,"continuationSeparator")]:
            note = OxmlElement("w:footnote"); note.set(qn("w:id"), str(nid)); note.set(qn("w:type"), typ)
            p=OxmlElement("w:p"); r=OxmlElement("w:r"); r.append(OxmlElement("w:"+typ)); p.append(r); note.append(p); self.notes.append(note)
        self.notes_part = XmlPart(PackURI("/word/footnotes.xml"),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml", self.notes, self.doc.part.package)
        self.doc.part.relate_to(self.notes_part, RT.FOOTNOTES)
        self.note_no = 0

    def p(self, text="", bold_prefix=None, size=None):
        p = self.doc.add_paragraph()
        if bold_prefix:
            p.add_run(bold_prefix + " ").bold = True
        p.add_run(str(text))
        if size:
            for r in p.runs: r.font.size=Pt(size)
        if not text and not bold_prefix:
            p.paragraph_format.line_spacing = Pt(size or 3)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
        return p

    def heading(self, text, level=1, new_page=False):
        p = self.doc.add_heading(text, level)
        # Gắn ngắt trang vào chính tiêu đề: không tạo trang trống khi trang trước vừa đầy.
        if new_page: p.paragraph_format.page_break_before = True
        return p

    def note(self, paragraph, text, url=None, link_text="Nguồn trực tuyến"):
        self.note_no += 1
        ref = OxmlElement("w:footnoteReference"); ref.set(qn("w:id"), str(self.note_no))
        r = OxmlElement("w:r"); rp=OxmlElement("w:rPr"); vert=OxmlElement("w:vertAlign"); vert.set(qn("w:val"),"superscript")
        rp.append(vert); r.append(rp); r.append(ref); paragraph._p.append(r)
        note = OxmlElement("w:footnote"); note.set(qn("w:id"), str(self.note_no))
        p=OxmlElement("w:p"); pr=OxmlElement("w:pPr"); spacing=OxmlElement("w:spacing"); spacing.set(qn("w:after"),"40"); pr.append(spacing); p.append(pr)
        r=OxmlElement("w:r"); r.append(OxmlElement("w:footnoteRef")); p.append(r)
        r=OxmlElement("w:r"); rp=OxmlElement("w:rPr"); size=OxmlElement("w:sz"); size.set(qn("w:val"),"18"); rp.append(size); r.append(rp)
        t=OxmlElement("w:t"); t.set(qn("xml:space"),"preserve"); t.text=" "+text; r.append(t); p.append(r)
        if url:
            rid=self.notes_part.relate_to(url, RT.HYPERLINK, is_external=True)
            h=OxmlElement("w:hyperlink"); h.set(qn("r:id"),rid)
            rr=OxmlElement("w:r"); rp=OxmlElement("w:rPr"); col=OxmlElement("w:color"); col.set(qn("w:val"),"365B7D"); rp.append(col)
            sz=OxmlElement("w:sz"); sz.set(qn("w:val"),"18"); rp.append(sz); rr.append(rp)
            tt=OxmlElement("w:t"); tt.text=" "+link_text; rr.append(tt); h.append(rr); p.append(h)
        note.append(p); self.notes.append(note)

    def table(self, title, headers, rows, widths=None, font=10):
        self.table_no += 1
        p=self.p(f"Bảng {self.table_no}. {title}", size=11)
        p.paragraph_format.keep_with_next=True
        for r in p.runs:r.bold=True
        t=self.doc.add_table(rows=1, cols=len(headers)); t.autofit=False
        widths = widths or [6.5/len(headers)]*len(headers)
        for col,w in zip(t.columns,widths): col.width=Inches(w)
        props=t._tbl.tblPr
        borders=OxmlElement("w:tblBorders")
        for tag in ["top","left","bottom","right","insideH","insideV"]:
            el=OxmlElement("w:"+tag); el.set(qn("w:val"),"single"); el.set(qn("w:sz"),"4"); el.set(qn("w:color"),"D9D9D9"); borders.append(el)
        props.append(borders)
        repeat=OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for cell,txt,w in zip(t.rows[0].cells,headers,widths):
            cell.text=str(txt); cell.width=Inches(w)
            shade=OxmlElement("w:shd"); shade.set(qn("w:fill"),"E9EFF4"); cell._tc.get_or_add_tcPr().append(shade)
        for row in rows:
            cells=t.add_row().cells
            for cell,txt,w in zip(cells,row,widths): cell.text=str(txt); cell.width=Inches(w)
        for i,row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for j,cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3);p.paragraph_format.line_spacing=1.0
                    # Nếu ô chỉ chứa số, căn phải giúp so sánh độ lớn.
                    if i>0 and j>0 and not any(ch.isalpha() for ch in cell.text.replace("e-","")):
                        p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                    for run in p.runs:run.font.name=FONT;run.font.size=Pt(font);run.bold=i==0
        self.p("",size=3)
        return t

    def code(self, text, size=9):
        # Để Word tự xuống dòng mềm; không chèn newline làm hỏng cú pháp Python.
        for line in text.strip().splitlines():
            p=self.doc.add_paragraph(style="EDA Code")
            p.paragraph_format.keep_with_next=True
            shade=OxmlElement("w:shd");shade.set(qn("w:fill"),"F2F4F6");p._p.get_or_add_pPr().append(shade)
            r=p.add_run(line);r.font.name="Courier New";r.font.size=Pt(size)
        self.p("",size=3)

    def figure(self, fig, filename, title, source, width=6.3, height=None):
        self.figure_no += 1
        path=FIGURES/filename
        fig.savefig(path,dpi=190,facecolor="white",bbox_inches="tight")
        plt.close(fig)
        p=self.doc.add_paragraph();p.paragraph_format.space_after=Pt(3)
        p.paragraph_format.keep_with_next=True
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        if height: p.add_run().add_picture(str(path),width=Inches(width),height=Inches(height))
        else:p.add_run().add_picture(str(path),width=Inches(width))
        p=self.doc.add_paragraph(f"Hình {self.figure_no}. {title}",style="Caption")
        p.paragraph_format.keep_with_next=True
        self.p("Nguồn: "+source,size=9)
        self.catalog.append({"figure":self.figure_no,"title":title,"file":str(path.relative_to(ROOT)).replace("\\","/"),"source":source})


def simple_axes(figsize=(8.2,3.6)):
    fig,ax=plt.subplots(figsize=figsize,layout="constrained")
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    return fig,ax


def build(app, x):
    r=Report(); d=x["d"];c=x["c"];f=x["f"];n=len(d);m=x["metrics"]
    ds=x["desc"].set_index("variable"); a=x["anova"]; cl=x["cluster"]; top=x["corr"].iloc[0]
    date=datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y")
    source="github_features.csv kết hợp github_clean.csv theo repo_id; tập nền "+integer(n)+" repository."
    # Bìa
    r.p("HỌC PHẦN IE313",size=13)
    r.p("TRỰC QUAN HÓA DỮ LIỆU",size=13)
    r.p("",size=16)
    r.doc.add_heading("BÁO CÁO PHÂN TÍCH\nTHĂM DÒ DỮ LIỆU",0)
    r.doc.add_heading("Các yếu tố liên quan đến mức độ phổ biến của GitHub Repository",1)
    r.p("Thống kê mô tả • Matplotlib • Chủ đề • Tương quan • K-means • ANOVA",size=12)
    r.p("",size=16)
    r.table("Phạm vi báo cáo",["Thông tin","Giá trị"],[
        ["Đơn vị phân tích","Một GitHub repository, định danh bằng repo_id"],
        ["Dữ liệu đầu vào",f"{integer(len(x['raw']))} dòng raw; {integer(n)} repository hợp lệ"],
        ["Chỉ tiêu chính","Popularity = trung bình thứ hạng phần trăm của stars và forks"],
        ["Snapshot mục tiêu",str(m["snapshot"])],
        ["Bộ dữ liệu","Các file hiện có trong analysis/data/"],
        ["Ngày xuất báo cáo",date],
        ["Mã tái lập","analysis/generate_eda_report.py"]],[1.6,4.9],font=11)
    r.p("Báo cáo được tính lại từ dữ liệu đi kèm project. Kết quả mô tả mẫu quan sát, không suy rộng mặc định cho toàn GitHub và không chứng minh quan hệ nhân quả.",size=11)

    r.heading("Tóm tắt kết quả",new_page=True)
    findings=[
        ("Quy mô và khóa dữ liệu.",f"Có {integer(n)} repository trong bảng clean và features, giữ lại {number(m['retention_pct'])}% so với raw. Hai bảng có khóa repo_id duy nhất và cùng tập ID, cho phép nối một–một."),
        ("Hình dạng phân phối.",f"Stars có trung vị {integer(ds.loc['star_count','median'])}, thấp hơn trung bình {number(ds.loc['star_count','mean'])}. Dung lượng có trung vị {integer(ds.loc['size_kb','median'])} KB và skewness {number(ds.loc['size_kb','skew'])}; một số repository rất lớn làm trung bình tăng mạnh."),
        ("Chỉ số phổ biến.",f"Popularity trung vị {number(ds.loc['popularity','median'],4)}, trung bình {number(ds.loc['popularity','mean'],4)}. Trung bình gần 0,5 xuất phát từ cách tính thứ hạng phần trăm; chỉ số này không phải xác suất thành công."),
        ("Mối liên hệ nổi bật.",f"Trong các biến số được xét, {top.variable} có |Spearman| lớn nhất với popularity: {number(top.spearman,3)}. Đây là liên hệ quan sát; các trường được đo ở thời điểm khác nhau và có thể cùng phản ánh sự chú ý của cộng đồng."),
        ("Khác biệt nhóm.",f"ANOVA cho năm nhóm ngôn ngữ đông nhất có F = {number(a['F'],3)}, p = {pvalue(a['p'])}, nhưng eta² = {number(a['eta_squared'],4)} (khoảng {number(a['eta_squared']*100,2)}% biến thiên). P nhỏ không đồng nghĩa tác động lớn."),
        ("Gom nhóm.",f"K-means chọn K = {cl['k']} trong dải 2–6; silhouette = {number(m['cluster_silhouette'],3)}. Cụm có hoạt động 90 ngày, dung lượng và số topic cao hơn đồng thời có popularity trung vị cao hơn, nhưng không thể kết luận đó là nguyên nhân."),
        ("Chủ đề và độ phủ.",f"{integer(m['topic_covered'])} repository có ít nhất một topic ({number(m['topic_covered']/n*100,2)}%); có {integer(m['topic_unique'])} nhãn khác nhau. Phân tích đa nhãn phải đếm repository phân biệt cho từng topic, tránh cộng các tỷ lệ thành 100%."),
    ]
    for title,text in findings:r.p(text,bold_prefix=title)
    r.p("Khi trình bày: mở Dashboard, nêu câu hỏi của biểu đồ, đọc đơn vị và phạm vi, chỉ ra một vài số liệu chính, rồi giải thích giới hạn. Toàn bộ 25 biểu đồ hiện có được đưa vào phụ lục cùng chú thích và cú pháp vẽ.")

    r.heading("1. Mục tiêu, câu hỏi và nguồn dữ liệu",new_page=True)
    r.p("Nghiên cứu mô tả mức độ phổ biến của repository và các yếu tố đi kèm: quy mô, hoạt động phát triển, tuổi dự án, ngôn ngữ, giấy phép, topic và sự theo dõi của cộng đồng. EDA nhằm phát hiện đặc điểm dữ liệu, bất thường và giả thuyết cần kiểm tra tiếp; chưa xây dựng mô hình dự báo hay thiết kế thực nghiệm nhân quả.")
    r.table("Câu hỏi nghiên cứu và đầu ra",["Câu hỏi","Phân tích phù hợp"],[
        ["RQ1. Dữ liệu đại diện cho những repository nào?","Quy mô, độ phủ, khóa dữ liệu, giá trị thiếu và thời điểm đo."],
        ["RQ2. Các chỉ số tập trung và phân tán ra sao?","Mean/median/mode; SD, variance, IQR, range; skewness, kurtosis."],
        ["RQ3. Yếu tố nào đồng biến/nghịch biến với popularity?","Pearson, Spearman, scatter và heatmap; số cặp hợp lệ."],
        ["RQ4. Ngôn ngữ, giấy phép và topic khác nhau thế nào?","Phân bố nhóm, độ phủ đa nhãn, ANOVA và kích thước hiệu ứng."],
        ["RQ5. Có những cấu hình repository nào?","K-means, silhouette, hồ sơ cụm; PCA phục vụ hiển thị."],
        ["RQ6. Các cohort theo năm khác nhau ra sao?","Quy mô và chỉ số tại snapshot theo năm tạo/push cuối."]],[2.65,3.85])
    r.table("Kiểm kê ba bảng theo vai trò",["Bảng","Số dòng","Số cột","ID trùng","Vai trò"],[
        [row.stage,integer(row.rows),integer(row.columns),integer(row.duplicate_ids),
         {"raw":"Nguồn ban đầu","clean":"Dữ liệu làm sạch và làm giàu","features":"Biến số/mã hóa phục vụ EDA"}[row.stage]]
        for row in x["overview"].itertuples()],[.65,.8,.7,.7,3.65])
    p=r.p("Báo cáo đọc trực tiếp raw, clean và features; đối chiếu các bảng log1p/scaler, ma trận sparse và manifest. Các bảng EDA được cung cấp sẵn được giữ làm tài liệu đối chiếu, không coi là bằng chứng thay cho việc tính lại.")
    r.note(p,"Nguồn nội bộ: data/raw/github_repos_chua_chuan_hoa_raw.csv; data/processed/github_clean.csv, github_features.csv, feature_manifest.json và preprocessing_manifest.json. Dấu SHA-256 của từng file được lưu trong outputs/reports/report_metrics.json.")

    r.heading("2. Chất lượng dữ liệu và phạm vi suy luận",new_page=True)
    r.heading("2.1. Giữ mẫu và tính nhất quán",2)
    r.p(f"Từ {integer(len(x['raw']))} ID raw còn {integer(n)} ID clean; {integer(m['removed_ids'])} ID không xuất hiện ở bảng clean. Manifest ghi nhóm not_found cho các trường hợp bị loại. Vì raw không có trường trạng thái làm giàu, lý do này là thông tin do manifest cung cấp, không phải kết luận có thể tái dựng hoàn toàn từ riêng raw.")
    r.p(f"Công thức popularity được tái tính bằng rank(method='average', pct=True) của stars và forks. Sai số tuyệt đối lớn nhất so với cột cung cấp là {m['target_max_error']:.2e}. Clean và features có cùng target khi nối theo repo_id; không nối theo thứ tự dòng và không xếp hạng lại sau khi lọc Dashboard.")
    r.code("popularity = (clean['star_count'].rank(method='average', pct=True)\n              + clean['forks_count'].rank(method='average', pct=True)) / 2")
    r.heading("2.2. Giá trị thiếu và cách diễn giải",2)
    miss=c.isna().sum();nonzero=miss[miss.gt(0)].sort_values(ascending=False)
    r.table("Các trường thiếu trong bảng clean",["Trường","Thiếu","Tỷ lệ","Cách xử lý/ý nghĩa"],[
        [col,integer(val),number(val/n*100,2)+"%",{"enrichment_error":"Trống khi không có lỗi; không coi tự động là lỗi đo.",
        "total_contributors_count":"Không có dữ liệu để phân tích contributors.","last_commit_date":"Không suy ra ngày commit cuối từ cột này.",
        "primary_language":"Features gán Unknown; vẫn cần ghi rõ nguồn thiếu.","license_key":"Features gán none; không đồng nghĩa một loại giấy phép.",
        "description":"Thiếu mô tả; ảnh hưởng phân tích văn bản."}.get(col,"Giữ dấu thiếu; n hợp lệ được ghi khi phân tích.")]
        for col,val in nonzero.items()],[1.85,.65,.65,3.35],font=9.5)
    r.p("Tỷ lệ ô thiếu của raw, clean và features không thể so trực tiếp như một chỉ số ‘chất lượng tăng/giảm’: số cột, ý nghĩa cột và quy tắc điền thiếu đã thay đổi. Các cột tỷ lệ trong features cũng có thể thiếu vì mẫu số không hợp lệ; không thay mọi giá trị thiếu bằng 0.")
    r.p("Nguồn cho bảng: github_clean.csv; tỷ lệ = số ô thiếu của cột / số repository clean.",size=9)

    r.heading("2.3. Độ phủ, thời điểm đo và tính độc lập",2,new_page=True)
    fig,ax=simple_axes((8.2,3.5))
    missing_plot=nonzero.sort_values()/n*100
    ax.barh(missing_plot.index,missing_plot.values,color=BLUE);ax.set_xlabel("Tỷ lệ thiếu trong clean (%)");ax.set_xlim(0,105)
    ax.tick_params(axis="y",labelsize=8)
    r.figure(fig,"quality_missing.png","Độ thiếu khác nhau giữa các trường", "github_clean.csv; mỗi cột dùng cùng mẫu số n = "+integer(n)+".")
    r.p("Ba cột trống hoàn toàn có ý nghĩa khác nhau: enrichment_error là trường ghi lỗi, còn contributors và last_commit_date không cung cấp phép đo dùng được. Các giá trị thiếu ở ngôn ngữ, giấy phép và mô tả cần được giữ dấu vết khi diễn giải.",bold_prefix="Đọc hình.")
    r.code("missing_pct = clean.isna().mean().mul(100)\nax.barh(missing_pct[missing_pct.gt(0)].index,\n        missing_pct[missing_pct.gt(0)].values)")
    t=x["times"]
    r.p(f"Repository được tạo từ {t['created_at'].min().strftime('%d/%m/%Y')} đến {t['created_at'].max().strftime('%d/%m/%Y')}. Năm đầu và năm cuối không bao phủ đủ 12 tháng. Mẫu có stars nhỏ nhất {integer(c.star_count.min())}; vì vậy không đại diện cho cả các repository ít hoặc không có stars trên GitHub.")
    r.p(f"Snapshot target là {t['collected_at'].min().strftime('%d/%m/%Y %H:%M:%S')} UTC, còn làm giàu diễn ra ngày {t['enrichment_collected_at'].min().strftime('%d/%m/%Y')}, muộn hơn khoảng {number(m['enrichment_delay_min_days'],2)}–{number(m['enrichment_delay_max_days'],2)} ngày. Khi dự báo popularity tại snapshot, dùng biến đo sau đó có nguy cơ dùng thông tin tương lai; cần xác nhận mốc đo trước Modeling.")
    r.p(f"Có {integer(m['push_after_snapshot'])} pushed_at và {integer(m['update_after_snapshot'])} updated_at muộn hơn collected_at. Một timestamp chung đánh dấu đầu đợt thu thập có thể giải thích chênh lệch, nhưng đây mới là giả thuyết. Báo cáo không tự sửa timestamp.")
    r.p(f"Có {integer(m['owners'])} owner, trong đó {integer(m['multi_owners'])} owner sở hữu nhiều repo; {integer(m['multi_owner_repos'])} repo ({number(m['multi_owner_repos']/n*100,2)}%) thuộc các owner này. Vì vậy các quan sát có thể phụ thuộc nhau. P-value và ANOVA phải được hiểu như bằng chứng thăm dò trong mẫu, chưa xác nhận suy luận độc lập.")

    r.heading("3. Quy trình trực quan hóa theo bài giảng",new_page=True)
    p=r.p("Áp dụng năm bước của Bài 04: làm rõ câu hỏi; hiểu dữ liệu và phác họa; chọn thông điệp; chọn họa đồ; hoàn thiện màu sắc, kích thước, tỉ lệ và nhãn để phục vụ thông điệp.")
    r.note(p,"Tài liệu học phần IE313, Bai04_Cong_cu_TQ.pdf, trang 4, ‘Các bước trực quan dữ liệu’. Nội dung được đối chiếu với slide do nhóm cung cấp.")
    r.table("Áp dụng năm bước vào dữ liệu repository",["Bước","Thực hiện trong project"],[
        ["1. Câu hỏi","Ví dụ: dung lượng và hoạt động 90 ngày phân tán ra sao; có liên hệ với popularity không?"],
        ["2. Hiểu dữ liệu","Kiểm tra repo_id, đơn vị KB/ngày/count, số thiếu, thang target, timestamp và cỡ mẫu sau lọc."],
        ["3. Thông điệp","Mean lớn hơn median với biến đếm lệch; subscribers có liên hệ đơn điệu; hiệu ứng ngôn ngữ nhỏ."],
        ["4. Họa đồ","Histogram/boxplot cho phân bố; scatter/heatmap cho liên hệ; bar cho so sánh; pie cho cơ cấu; line cho cohort."],
        ["5. Thiết kế","Màu xanh trầm nhất quán; trục có đơn vị, số n, chú thích log1p; nhóm ít gặp gộp Other khi phù hợp; chú giải và syntax ngay dưới hình."]],[1.25,5.25])
    r.heading("Quy ước đọc hình và giới hạn yêu cầu",2)
    r.p("Bộ 25 hình chính được giữ đúng năm nhóm và định nghĩa của notebook 07: 5 histogram, 5 scatter, 5 bar so sánh, 5 pie và 5 đường theo năm. Như vậy đây là 25 biểu đồ, không phải 25 kiểu đồ họa khác nhau. Nếu tiêu chí môn học yêu cầu năm loại đồ họa khác nhau trong từng nhóm, phần đa dạng loại vẫn cần mở rộng và không được xem là đã đáp ứng chỉ bằng số lượng hình.")
    r.p("Các hình bổ sung trong báo cáo dùng boxplot, ma trận màu, đường silhouette và PCA để giải thích các phân tích. Biểu đồ log1p vẫn giữ đủ các giá trị 0; thay đổi thang hiển thị không đồng nghĩa xóa ngoại lệ. Mean, median và IQR của phần diễn giải luôn ghi rõ đang ở đơn vị gốc hay thang biến đổi.")
    r.p("Phụ lục A trình bày từng biểu đồ theo mẫu: mục đích → hình → chú thích trục/đơn vị → đọc số liệu → giải thích → cú pháp. Các số của phụ lục là toàn mẫu; Dashboard sẽ tính lại chúng khi bộ lọc thay đổi, ngoại trừ các nguồn được ghi rõ toàn mẫu.")

    r.heading("4. Thống kê mô tả: trung tâm, phân tán và hình dạng",new_page=True)
    r.heading("4.1. Hướng trung tâm và độ phân tán",2)
    select=["popularity","star_count","forks_count","size_kb","commits_last_90_days","total_commits_count","repo_age_days","num_topics","subscribers_count"]
    labels={"popularity":"Popularity","star_count":"Stars","forks_count":"Forks","size_kb":"Dung lượng (KB)","commits_last_90_days":"Commit 90 ngày","total_commits_count":"Tổng commit","repo_age_days":"Tuổi (ngày)","num_topics":"Số topic","subscribers_count":"Subscribers"}
    r.table("Thống kê trung tâm và phân tán, đơn vị gốc",["Biến","Mean","Median","SD","IQR"],[
        [labels[col],number(ds.loc[col,"mean"],3 if col=="popularity" else 2),number(ds.loc[col,"median"],3 if col=="popularity" else 2),
         number(ds.loc[col,"std"],3 if col=="popularity" else 2),number(ds.loc[col,"iqr"],3 if col=="popularity" else 2)]
        for col in select],[1.4,1.3,1.25,1.3,1.25],font=9)
    r.p("Mean dùng toàn bộ độ lớn nên nhạy với các giá trị rất lớn; median mô tả vị trí 50% và ổn định hơn với đuôi dài. SD là độ lệch chuẩn mẫu (ddof = 1); IQR = Q3 − Q1 cho biết độ trải của 50% quan sát giữa. Bảng đầy đủ có variance, min/max, range, Q1/Q3 và n tại outputs/tables/report/descriptive.csv.")
    for col in ["star_count","size_kb","commits_last_90_days"]:
        row=ds.loc[col]
        r.p(f"{labels[col]}: mean {number(row['mean'])}, median {number(row['median'])}; SD {number(row['std'])}, IQR {number(row['iqr'])}. Khoảng quan sát {number(row['min'])}–{number(row['max'])}. Chênh lệch mean–median phản ánh sự bất cân đối phân phối, không phải lỗi làm tròn.")
    r.heading("Mốt (mode) và nhóm phổ biến",2)
    row=ds.loc["commits_last_90_days"]
    r.p(f"Mốt của commit 90 ngày là {row['mode_values_preview']}, xuất hiện {integer(row['mode_frequency'])} lần. Có {integer(row['zeros'])} repository không có commit trong cửa sổ đo; không nên đổi số 0 thành thiếu, cũng không kết luận dự án đã bị bỏ rơi chỉ từ chỉ báo này.")
    vc=d.primary_language.value_counts(); lic=d.license_key.value_counts()
    r.p(f"Mốt ngôn ngữ chính là {vc.index[0]} ({integer(vc.iloc[0])} repo, {number(vc.iloc[0]/n*100,1)}%); mốt giấy phép là {lic.index[0]} ({integer(lic.iloc[0])} repo, {number(lic.iloc[0]/n*100,1)}%). Với các biến gần liên tục có nhiều mốt đồng hạng, báo cáo CSV giữ cả số lượng mốt và tần suất, không diễn giải một mốt tùy ý là mức điển hình.")

    r.heading("4.2. Hình dạng, ngoại lệ và phép biến đổi",2,new_page=True)
    r.table("Hình dạng và số quan sát ngoài hàng rào IQR",["Biến","Skewness","Excess kurtosis","Ngoài IQR","Số 0"],[
        [labels[col],number(ds.loc[col,"skew"],3),number(ds.loc[col,"excess_kurtosis"],3),integer(ds.loc[col,"iqr_outliers"]),integer(ds.loc[col,"zeros"])]
        for col in select],[1.55,1.1,1.35,1.3,1.2],font=9.5)
    r.p("Skewness dương chỉ đuôi phải dài; excess kurtosis mô tả độ nặng đuôi so với phân phối chuẩn. Các giá trị rất lớn của dung lượng và tổng commit cho thấy mean/SD cần đọc cùng median/IQR. Skewness gần 0 của popularity không chứng minh phân phối chuẩn.")
    r.p("‘Ngoài IQR’ là số quan sát nhỏ hơn Q1 − 1,5×IQR hoặc lớn hơn Q3 + 1,5×IQR. Đây là cờ thăm dò, không đủ để gắn nhãn dữ liệu sai. Báo cáo giữ các quan sát này và dùng log1p để quan sát phần lớn mẫu rõ hơn.")
    fig,axs=plt.subplots(1,2,figsize=(8.4,3.2),layout="constrained")
    axs[0].hist(d.size_kb,bins=40,color=BLUE);axs[0].set_xlabel("Dung lượng (KB), thang gốc");axs[0].set_ylabel("Số repository")
    axs[1].hist(np.log1p(d.size_kb),bins=40,color=TEAL);axs[1].set_xlabel("ln(1 + dung lượng KB)");axs[1].set_ylabel("Số repository")
    for ax in axs:ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
    r.figure(fig,"raw_log_size.png","Cùng dữ liệu dung lượng trên thang gốc và log1p",source,width=5.7)
    r.p("Hình trái bị kéo dài bởi một số giá trị lớn; hình phải nén đuôi để thấy phần trung tâm. Hai hình đều dùng đủ mẫu và cùng số bin, nhưng khoảng bin nằm trên hai thang đo khác nhau. Log1p giảm độ lệch trong dữ liệu này, không tự đảm bảo phân phối chuẩn.",bold_prefix="Giải thích.")
    r.code("ax_raw.hist(df['size_kb'], bins=40)\nax_log.hist(np.log1p(df['size_kb']), bins=40)")

    r.heading("5. Đối chiếu các file log1p và chuẩn hóa",new_page=True)
    r.p("Bảng số gốc có 21 cột; bốn bảng biến đổi gồm 12 biến đếm. Quy trình tái tạo: điền median nếu cần → log1p → MinMaxScaler, StandardScaler hoặc RobustScaler. Các scaler được fit sau log1p, không fit trực tiếp vào số KB gốc.")
    r.table("Dung lượng qua các phiên bản EDA",["Phiên bản","Median","SD","Skewness","Ngoài IQR"],[
        [z.version,number(z.median,4),number(z.sd,4),number(z.skewness,4),integer(z.iqr_outliers)]
        for z in x["scale_table"].itertuples()],[1.05,1.5,1.5,1.25,1.2],font=10)
    r.p("Scaler tuyến tính dương giữ skewness sau log1p. SD mẫu của z-score hơi lớn hơn 1 vì StandardScaler fit với ddof = 0, còn bảng dùng ddof = 1. RobustScaler dùng median/IQR để định thang, không loại ngoại lệ.")
    fig,axs=plt.subplots(1,3,figsize=(8.4,3.0),layout="constrained")
    for ax,kind in zip(axs,["minmax","zscore","robust"]):
        ax.hist(x["scales"][kind].size_kb,bins=35,color=BLUE);ax.set_title(kind);ax.set_xlabel("Giá trị biến đổi");ax.set_ylabel("Số repo")
        ax.spines[["top","right"]].set_visible(False)
    r.figure(fig,"scaling.png","Ba thang chuẩn hóa của log1p(size_kb)","data/processed/chuan_hoa/eda_numeric_*.csv; toàn mẫu, không lọc theo vị trí dòng.",width=5.7)
    r.p("Ba histogram có hình dạng tương tự, khác đơn vị trục X. Sai số tái dựng đều dưới 10⁻¹². Do các file không có khóa dòng, đối chiếu này chỉ kiểm tra các phiên bản số với nhau, chưa xác nhận cách ghép từng dòng với target.")
    p=r.p("Các file chuẩn hóa đã fit toàn mẫu chỉ dành cho EDA. Khi đánh giá mô hình, phải fit imputer/scaler trên tập huấn luyện trong từng fold rồi transform tập kiểm định.")
    r.note(p,"scikit-learn, ‘StandardScaler’, tài liệu API; tham khảo cách định tâm và chia thang.","https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html","StandardScaler")
    r.code("numeric = raw_numeric[count_cols]\nlogged = np.log1p(numeric.fillna(numeric.median()))\nzscore = StandardScaler().fit_transform(logged)\nax.hist(zscore[:, column_index], bins=35)")

    r.heading("6. Ngôn ngữ, giấy phép và đặc điểm định tính",new_page=True)
    language=d.groupby("primary_language").agg(n=("repo_id","size"),mean=("popularity","mean"),median=("popularity","median")).sort_values("n",ascending=False)
    r.table("Mười nhóm ngôn ngữ có nhiều repository nhất",["Ngôn ngữ","Số repo","Tỷ trọng","Mean pop.","Median pop."],[
        [idx,integer(z.n),number(z.n/n*100,2)+"%",number(z["mean"],4),number(z["median"],4)]
        for idx,z in language.head(10).iterrows()],[1.65,1.05,1.1,1.35,1.35])
    r.p("Thứ tự top nhóm được chọn theo số repository, không theo popularity cao nhất. Unknown biểu diễn thiếu thông tin ngôn ngữ chính. Chênh lệch giữa mean và median cho thấy chỉ dùng một cột trung bình có thể bỏ qua cấu trúc phân phối trong nhóm.")
    rows=[]
    for col in ["license_key","has_issues","has_wiki","readme_present"]:
        vc=d[col].value_counts();label=str(vc.index[0]);num=int(vc.iloc[0])
        rows.append([col,label,integer(num),number(num/n*100,1)+"%"])
    r.table("Độ phủ của nhóm phổ biến nhất",["Đặc điểm","Nhóm nhiều nhất","Số repo","Tỷ trọng"],rows,[2.0,1.8,1.3,1.4])
    r.p("Biến bật Issues, Wiki và có README mô tả trạng thái của repository. Độ phủ rất cao của một trạng thái làm nhóm đối chứng nhỏ hơn; khác biệt trung bình giữa hai nhóm có thể đi cùng khác biệt chủ đề, tuổi và owner. Không kết luận bật một chức năng sẽ làm popularity tăng.")
    r.p("Giấy phép none là nhãn thay thế giá trị thiếu trong features, không phải một giấy phép cụ thể. Ngôn ngữ chính chỉ chọn một giá trị cho repository; phân tích languages dạng danh sách hoặc TF-IDF mô tả nhiều ngôn ngữ trong cùng repository nên số đếm khác nhau là bình thường.")
    r.p("Đối chiếu đồ thị: các biểu đồ 11–20 ở Phụ lục A trình bày so sánh popularity và tỷ trọng của các nhóm này; mỗi hình có diễn giải số liệu và syntax Matplotlib.")

    r.heading("7. Chủ đề, văn bản và độ phủ",new_page=True)
    r.heading("7.1. Topic gốc: đếm theo repository",2)
    r.p(f"Parse danh sách topics từ clean và loại nhãn lặp trong từng repository cho {integer(m['topic_assignments'])} cặp repo–topic; {integer(m['topic_unique'])} topic khác nhau. Có {integer(m['topic_covered'])} repo có ít nhất một topic và {integer(n-m['topic_covered'])} repo không có topic. Mẫu số của coverage là toàn bộ {integer(n)} repository, kể cả repo không gắn nhãn.")
    top_topics=x["topics"].head(10)
    fig,ax=simple_axes((8.2,3.8));v=top_topics.iloc[::-1]
    ax.barh(v.topic,v.repositories,color=BLUE);ax.set_xlabel("Số repository có topic (không trùng repo trong một topic)")
    for i,count in enumerate(v.repositories):ax.text(count+10,i,integer(count),va="center",fontsize=8)
    ax.set_xlim(0,v.repositories.max()*1.13)
    r.figure(fig,"topics_top10.png","Mười topic có độ phủ lớn nhất", "github_clean.csv:topics; đếm trực tiếp nhãn JSON, không dùng tổng trọng số TF-IDF.")
    t=top_topics.iloc[0]
    r.p(f"Topic {t.topic} có {integer(t.repositories)} repo, độ phủ {number(t.coverage_pct,2)}%; popularity trung vị của nhóm này là {number(t.median_popularity,4)}. Một repository có thể đồng thời thuộc ai, llm và agent. Vì nhóm chồng lấn, tổng tỷ trọng các topic có thể vượt 100% và không phù hợp đưa vào một biểu đồ tròn như các phần rời nhau.",bold_prefix="Đọc hình.")
    r.p("Tần suất cao cho biết nhãn phổ biến trong mẫu đã chọn, không đo quy mô toàn ngành và không chứng minh việc thêm topic gây tăng popularity. Một số nhãn gần nghĩa vẫn khác chuỗi; không tự gộp các nhãn nếu chưa có quy tắc ngữ nghĩa rõ ràng.",bold_prefix="Giải thích.")
    r.code("topic_rows = df[['repo_id', '_topics']].explode('_topics').dropna()\ncounts = topic_rows.drop_duplicates().groupby('_topics')['repo_id'].nunique()\nax.barh(counts.nlargest(10).iloc[::-1].index, counts.nlargest(10).iloc[::-1])")

    r.heading("7.2. Topic theo cohort năm tạo",2,new_page=True)
    cov=x["topic_cov"];fig,ax=simple_axes((8.2,3.8))
    for topic in cov:ax.plot(cov.index,cov[topic],marker="o",label=topic)
    ax.set_xticks(cov.index);ax.set_xlabel("Năm tạo repository (cohort)");ax.set_ylabel("Repo có topic / số repo của cohort (%)");ax.legend(ncol=5,fontsize=8,frameon=False)
    r.figure(fig,"topic_cohorts.png","Độ phủ năm topic trong từng cohort", "topics và created_at của clean; mẫu số riêng cho từng năm, chỉ mô tả tại snapshot.")
    for topic in [t for t in ["ai","agent","mcp"] if t in cov]:
        vals=cov[topic]
        r.p(f"{topic}: độ phủ lần lượt theo năm " + "; ".join(f"{int(y)}: {number(v,2)}%" for y,v in vals.items()) + ".")
    r.p("Đường nối giúp so sánh tỷ trọng giữa các nhóm năm tạo, không phải lịch sử gắn topic của cùng repository. Năm 2023 và 2026 bao phủ các phần khác nhau của năm; chọn mẫu theo stars và tuổi dự án cũng có thể làm khác tỷ trọng. Vì vậy chỉ mô tả xu hướng giữa cohort, không kết luận tốc độ tăng trưởng của topic trên GitHub.",bold_prefix="Giải thích.")
    r.code("topic_rows = df[['repo_id', '_created_year', '_topics']].explode('_topics').dropna()\ntopic_rows = topic_rows.rename(columns={'_created_year': 'year', '_topics': 'topic'})\ntop5 = topic_rows.groupby('topic')['repo_id'].nunique().nlargest(5).index\nselected = topic_rows[topic_rows['topic'].isin(top5)]\ncount = selected.groupby(['year', 'topic'])['repo_id'].nunique().unstack(fill_value=0)\ncoverage = count.reindex(columns=top5).div(df.groupby('_created_year').size(), axis=0) * 100\nfor topic in coverage:\n    ax.plot(coverage.index, coverage[topic], marker='o', label=topic)",size=8.5)
    r.p("Số repository làm mẫu số theo năm: "+"; ".join(f"{int(z.year)}: {integer(z.n)}" for z in x["cohorts"].itertuples())+". Các median theo cohort được trình bày ở Mục 11.",size=11)

    r.heading("7.3. TF-IDF, ngôn ngữ và mô tả",2,new_page=True)
    r.table("Độ phủ các ma trận mã hóa cung cấp sẵn",["Ma trận","Dòng × cột","Vector 0","Tỷ lệ vector 0"],[
        [z.encoding,f"{integer(z.rows)} × {integer(z.columns)}",integer(z.zero_rows),number(z.zero_pct,2)+"%"]
        for z in x["sp_table"].itertuples()],[1.6,1.8,1.4,1.7])
    r.p("Tần suất token được tính bằng số dòng có giá trị khác 0 theo cột, không phải tổng trọng số TF-IDF. TF-IDF đã chuẩn hóa trọng số và giới hạn vocabulary; vector toàn 0 có thể do thiếu văn bản hoặc mọi token bị loại khỏi vocabulary. Vì vậy số vector 0 không được gọi chung là số repository thiếu dữ liệu gốc.")
    r.p("Các ma trận không kèm file metadata khóa dòng. Báo cáo chỉ phân tích tổng hợp theo cột; không ghép vector từng dòng với popularity theo vị trí. Số cột được đối chiếu với danh sách tên đặc trưng trước khi dùng.")
    fig,axs=plt.subplots(1,2,figsize=(8.4,4),layout="constrained")
    for ax,kind in zip(axs,["languages","description"]):
        v=x["sparse"][kind]["table"].head(8).iloc[::-1]
        ax.barh(v.token,v.nonzero_documents,color=BLUE if kind=="languages" else TEAL)
        ax.set_title(kind);ax.set_xlabel("Số vector có token ≠ 0");ax.tick_params(axis="y",labelsize=8);ax.spines[["top","right"]].set_visible(False)
    r.figure(fig,"encoded_tokens.png","Token ngôn ngữ và mô tả thường gặp", "chuyen_doi_phan_loai/tfidf_languages.npz và tfidf_description.npz, kèm tên đặc trưng; toàn mẫu.")
    r.p("Một repository có nhiều ngôn ngữ và nhiều token mô tả. Python trong ma trận languages có thể xuất hiện ở repository mà ngôn ngữ chính là ngôn ngữ khác. Token ‘open source’ là một bigram của mô tả, không phải một nhãn topic.",bold_prefix="Đọc hình và giải thích.")
    r.code("nonzero_documents = np.asarray((matrix != 0).sum(axis=0)).ravel()\nax.barh(feature_names[top_indices], nonzero_documents[top_indices])")

    r.heading("8. Phân tích tương quan",new_page=True)
    p=r.p("Pearson đánh giá liên hệ tuyến tính trên số gốc; Spearman đánh giá liên hệ đơn điệu thông qua thứ hạng và thường dễ đọc hơn với biến đếm lệch mạnh. Mỗi cặp được loại thiếu/không hữu hạn riêng; không điền 0 để làm tăng cỡ mẫu. Stars và forks tạo nên target nên không coi tương quan của chúng với target là bằng chứng độc lập về yếu tố giải thích.")
    r.note(p,"SciPy, ‘spearmanr’, tài liệu API về hệ số tương quan thứ hạng Spearman.","https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html","Spearman")
    r.table("Các biến có |Spearman| lớn nhất với popularity",["Biến","n cặp","Pearson","Spearman"],[
        [z.variable,integer(z.n),number(z.pearson,4),number(z.spearman,4)] for z in x["corr"].head(12).itertuples()],[3.0,1.0,1.25,1.25],font=10)
    r.p("Hai hệ số có thể khác nhau đáng kể: Pearson của total_commits_count gần 0 trong khi Spearman dương, phù hợp với việc quan hệ thứ hạng không nhất thiết tuyến tính trên thang đếm gốc. Với tỷ lệ pr_merge_ratio, số cặp ít hơn vì có giá trị thiếu; phải đọc n cùng hệ số.")
    r.p("Toàn bộ danh sách biến, Pearson, Spearman và n cặp được xuất tại outputs/tables/report/correlation.csv. Danh sách này không bao gồm repo_id và hai thành phần stars/forks tạo nên target. Không chuyển mức tương quan thành phần trăm tác động hoặc khả năng dự báo khi chưa xây dựng và đánh giá mô hình.")
    r.heading("8.1. Độ mạnh và chiều của liên hệ",2,new_page=True)
    fig,ax=simple_axes((8.2,4.0));v=x["corr"].head(8).iloc[::-1]
    ax.barh(v.variable,v.spearman,color=[TEAL if z>=0 else GRAY for z in v.spearman]);ax.axvline(0,color=GRAY,lw=.8)
    ax.set_xlabel("Spearman với popularity");ax.set_xlim(-.25,.75);ax.tick_params(axis="y",labelsize=8)
    r.figure(fig,"correlation_rank.png","Độ mạnh và chiều của liên hệ thứ hạng",source)
    r.p(f"{top.variable} đứng đầu với Spearman {number(top.spearman,3)}. Commits 90 ngày và dung lượng có liên hệ dương yếu hơn; tuổi repository có liên hệ âm trong mẫu. Thứ tự này chỉ phản ánh các biến được xét, cách chọn mẫu và thời điểm đo.",bold_prefix="Đọc hình.")
    r.p("Trục X là hệ số Spearman, không phải số lượng repository. Danh sách trong hình chỉ gồm tám biến đứng đầu theo trị tuyệt đối; giá trị tuổi và dung lượng được đối chiếu trong bảng đầy đủ. Chiều dài thanh cho thấy mức liên hệ giữa thứ hạng của hai đại lượng, không đo một đơn vị thay đổi của đặc trưng làm popularity thay đổi bao nhiêu.",bold_prefix="Chú thích và giải thích.")
    r.code("pairs = df[[feature, 'popularity']].replace([np.inf, -np.inf], np.nan).dropna()\nrho = pairs[feature].corr(pairs['popularity'], method='spearman')\nax.barh(correlation_table['variable'], correlation_table['spearman'])")

    r.heading("8.2. Đồng biến giữa các đặc trưng và giới hạn diễn giải",2,new_page=True)
    cols=["popularity","subscribers_count","size_kb","commits_last_90_days","total_commits_count","repo_age_days","num_topics"]
    matrix=d[cols].corr(method="spearman")
    fig,ax=plt.subplots(figsize=(8,5.2),layout="constrained")
    im=ax.imshow(matrix,vmin=-1,vmax=1,cmap="RdBu_r")
    short=["Popularity","Subscribers","Size KB","Commit 90d","Tổng commit","Tuổi (ngày)","Số topic"]
    ax.set_xticks(range(len(cols)),short,rotation=38,ha="right",fontsize=8);ax.set_yticks(range(len(cols)),short,fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):ax.text(j,i,f"{matrix.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(matrix.iloc[i,j])>.65 else "#172b3d")
    fig.colorbar(im,ax=ax,shrink=.85,label="Spearman")
    r.figure(fig,"correlation_heatmap.png","Liên hệ giữa target và một số đặc trưng",source,width=5.8)
    r.p("Màu đỏ biểu thị đồng biến, xanh biểu thị nghịch biến; thang đối xứng −1 đến 1. Đường chéo bằng 1 là tự tương quan và không phải phát hiện. Ma trận gợi ý các biến có thể trùng thông tin, nhưng không dùng riêng hệ số tương quan để tự động loại biến.",bold_prefix="Chú thích và đọc hình.")
    r.p("commit_rate_90d bằng commits_last_90_days/90, nên không tính như một phát hiện độc lập. Các chỉ số hoạt động có thể cùng tăng khi dự án nhận chú ý; yếu tố owner, chủ đề và tuổi có thể gây nhiễu. Khác thời điểm snapshot/làm giàu còn hạn chế việc dùng các liên hệ này cho dự báo trước thời điểm đo.")
    r.code("corr = df[columns].corr(method='spearman')\nimage = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')\nfig.colorbar(image, ax=ax)")

    r.heading("9. So sánh nhóm và ANOVA",new_page=True)
    r.p("Chọn năm nhóm primary_language có số repository lớn nhất; Unknown được giữ như nhóm thiếu thông tin, không xem như một ngôn ngữ thực. Biến đáp ứng là popularity. H₀: các trung bình nhóm bằng nhau; H₁: ít nhất một trung bình khác. Mức ý nghĩa tham chiếu α = 0,05.")
    r.table("Mô tả các nhóm dùng trong kiểm định",["Nhóm","n","Mean","Median","SD"],[
        [z.group,integer(z.n),number(z.mean,4),number(z.median,4),number(z.std,4)] for z in a["groups"].itertuples()],[1.6,1.0,1.3,1.3,1.3])
    tests=[
        ["ANOVA cổ điển",f"F({a['df1']}, {a['df2']}) = {number(a['F'],4)}",pvalue(a['p'])],
        ["Welch ANOVA",f"F ≈ {number(a['Welch_F'],4)}",pvalue(a['Welch_p'])],
        ["Levene (tâm median)","Kiểm tra bằng nhau về phương sai",pvalue(a['Levene_p'])],
        ["Kruskal–Wallis","Kiểm tra khác biệt theo thứ hạng",pvalue(a['Kruskal_p'])],
    ]
    r.table("Kết quả kiểm định trên cùng tập nhóm",["Phép kiểm","Thống kê / mục đích","p-value"],tests,[1.7,3.3,1.5])
    r.p(f"Với n = {integer(a['n'])}, ANOVA bác bỏ giả thuyết các trung bình bằng nhau theo ngưỡng tham chiếu. Tuy nhiên eta² = {number(a['eta_squared'],6)}: khác biệt giữa năm nhóm giải thích khoảng {number(a['eta_squared']*100,3)}% tổng biến thiên popularity trong chính tập nhóm này. Chênh lệch quan sát nhỏ so với phân tán trong nhóm.")
    p=r.p("Levene p lớn hơn 0,05 chỉ cho biết chưa đủ bằng chứng bác bỏ phương sai bằng nhau, không chứng minh điều kiện này đúng. Welch cũng cho p nhỏ; Kruskal bổ sung góc nhìn thứ hạng, không tự động là phép kiểm bằng nhau của median nếu hình dạng phân phối khác nhau.")
    r.note(p,"SciPy, ‘f_oneway’, tài liệu về ANOVA một yếu tố, giả định độc lập và tùy chọn Welch.","https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html","ANOVA và Welch")

    r.heading("9.1. Hình dạng nhóm và kết luận thận trọng",2,new_page=True)
    fig,ax=simple_axes((8.2,4))
    bp=ax.boxplot(a["samples"],tick_labels=a["groups"].group,patch_artist=True,showfliers=True)
    for box in bp["boxes"]:box.set_facecolor("#DCE8EF");box.set_edgecolor(BLUE)
    ax.set_ylabel("Popularity");ax.set_xlabel("Năm nhóm ngôn ngữ đông nhất, có cả Unknown")
    r.figure(fig,"anova_boxplot.png","Phân phối popularity trong năm nhóm",
             f"github_features.csv; 5 nhóm primary_language đông nhất, n = {integer(a['n'])}; tập nền {integer(n)} repo. Unknown là nhóm thiếu thông tin.")
    r.p("Vạch trong hộp là median; hai cạnh hộp là Q1 và Q3; râu nằm trong hàng rào 1,5×IQR; các điểm bên ngoài được vẽ riêng nếu có. Các hộp chồng lấn nhiều cho thấy trong mỗi nhóm vẫn có độ trải rộng.",bold_prefix="Chú thích.")
    r.p("Nhóm TypeScript có mean quan sát cao hơn các nhóm được chọn, nhưng ANOVA toàn cục không xác định mọi cặp đều khác nhau. Báo cáo chưa thực hiện hậu kiểm từng cặp có hiệu chỉnh đa kiểm định; vì vậy không gắn kết luận ‘khác biệt có ý nghĩa’ cho từng cặp từ riêng bảng mean.")
    r.p(f"Đặc biệt, {number(m['multi_owner_repos']/n*100,1)}% repo thuộc owner có nhiều repo và target được xây dựng từ thứ hạng chung. Các điều kiện suy luận cần được thẩm tra thêm. Nếu mục tiêu là suy rộng hoặc ước lượng tác động ngôn ngữ, cần thiết kế mẫu, xét cụm owner, biến gây nhiễu và hậu kiểm phù hợp; không diễn giải ANOVA như ngôn ngữ gây ra popularity.")
    r.p("ANOVA cổ điển còn giả định phần dư trong từng nhóm có phân phối xấp xỉ chuẩn. Báo cáo chưa xác nhận điều kiện này bằng chẩn đoán phần dư; boxplot và cỡ mẫu lớn không thay thế được kiểm tra đó. Welch chỉ nới lỏng giả định phương sai bằng nhau, không sửa phụ thuộc giữa repository.",size=11)
    r.code("groups = [part['popularity'].dropna().to_numpy() for _, part in selected.groupby('primary_language')]\nF, p = stats.f_oneway(*groups)\nax.boxplot(groups, tick_labels=group_names, patch_artist=True)")
    r.p("Cú pháp trên minh họa cùng phép kiểm và kiểu hình; thứ tự group_names phải khớp groups. Mã đầy đủ đang chạy trong Dashboard: compute_anova và trang Gom nhóm & ANOVA.",size=10)

    r.heading("10. Gom nhóm repository bằng K-means",new_page=True)
    r.p("Bốn biến dùng gom nhóm là repo_age_days, num_topics, commits_last_90_days và size_kb. Lọc giá trị hữu hạn/không âm, áp dụng log1p rồi StandardScaler; target popularity, stars và forks không tham gia fit. Chọn K theo silhouette trong dải 2–6; đặt random_state = 42, n_init = 10. Silhouette tính trên mẫu tối đa 2.000 điểm với seed cố định để kiểm soát chi phí.")
    r.table("So sánh K trong dải thử",["K","Inertia","Silhouette"],[
        [z.k,number(z.inertia,2),number(z.silhouette,4)] for z in cl["selection"].itertuples()],[.8,2.8,2.9])
    fig,ax=simple_axes((8.2,3.4));s=cl["selection"]
    ax.plot(s.k,s.silhouette,marker="o",color=BLUE);ax.set_xticks(s.k);ax.set_xlabel("Số cụm K");ax.set_ylabel("Silhouette, mẫu tối đa 2.000")
    r.figure(fig,"cluster_selection.png","Lựa chọn số cụm trong dải đã thử", "log1p + StandardScaler trên bốn đặc trưng; toàn mẫu.")
    p=r.p(f"K = {cl['k']} cho silhouette lớn nhất ({number(m['cluster_silhouette'],4)}), nhưng giá trị dương vừa phải cho thấy cấu trúc cụm không tách biệt hoàn toàn. K này tốt nhất trong các giá trị đã thử theo chỉ tiêu này, không phải chứng minh số nhóm tự nhiên duy nhất của repository.")
    r.note(p,"scikit-learn, ‘silhouette_score’, tài liệu API. Hệ số so sánh độ gần trong cụm và khoảng cách tới cụm lân cận.","https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html","Silhouette")
    r.code("z = StandardScaler().fit_transform(np.log1p(df[cluster_columns]))\nmodel = KMeans(n_clusters=k, random_state=42, n_init=10).fit(z)\nscore = silhouette_score(z, model.labels_, sample_size=min(2000, len(z)), random_state=42)\nax.plot(selection['k'], selection['silhouette'], marker='o')")

    r.heading("10.1. Hồ sơ cụm và hình chiếu PCA",2,new_page=True)
    profiles=cl["profiles"]
    r.table("Median của các đặc trưng trong từng cụm",["Cụm","n","Tuổi ngày","Topic","Commit 90d","Size KB","Pop."],[
        [int(z.cluster),integer(z.n),number(z.median_age_days,1),number(z.median_topics,1),number(z.median_commits_90d,1),integer(z.median_size_kb),number(z.median_popularity,4)]
        for z in profiles.itertuples()],[.5,.8,1.1,.65,1.2,1.25,1.0],font=9)
    fig,ax=simple_axes((8.2,4.0))
    for k in sorted(np.unique(cl["labels"])):
        mask=cl["labels"]==k
        ax.scatter(cl["xy"][mask,0],cl["xy"][mask,1],s=8,alpha=.27,label=f"Cụm {k}",rasterized=True)
    ax.set_xlabel("Thành phần chính 1");ax.set_ylabel("Thành phần chính 2");ax.legend(frameon=False)
    r.figure(fig,"cluster_pca.png","PCA dùng để quan sát nhãn K-means", "PCA trên đúng ma trận bốn đặc trưng đã log1p + chuẩn hóa; không dùng target khi fit.")
    r.p(f"Hai trục PCA giữ {number(cl['variance']*100,2)}% phương sai của ma trận đã biến đổi. Mỗi điểm là một repo; màu là nhãn cụm K-means, không phải mức popularity. Chồng lấn trong hình hai chiều không mô tả đầy đủ khoảng cách ở không gian bốn chiều.",bold_prefix="Chú thích.")
    hi=profiles.loc[profiles.median_commits_90d.idxmax()];lo=profiles.loc[profiles.median_commits_90d.idxmin()]
    r.p(f"Cụm {int(hi.cluster)} có median commit 90 ngày {number(hi.median_commits_90d,0)}, topic {number(hi.median_topics,0)}, dung lượng {integer(hi.median_size_kb)} KB và popularity {number(hi.median_popularity,4)}. Cụm {int(lo.cluster)} có hoạt động gần đây và quy mô thấp hơn ở các median tương ứng, popularity {number(lo.median_popularity,4)}. Đây là tên mô tả cấu hình, không nên gắn nhãn ‘tốt/xấu’ hoặc ‘thành công/thất bại’.")
    r.code("xy = PCA(n_components=2).fit_transform(z)\nax.scatter(xy[:, 0], xy[:, 1], c=model.labels_, s=8, alpha=0.3)")

    r.heading("11. Diễn biến theo năm: chỉ là so sánh cohort",new_page=True)
    r.p("Dữ liệu không chứa chuỗi stars hoặc popularity lặp lại theo thời gian cho từng repository. Vì vậy các đường theo năm tạo và năm push cuối đều là nhóm cohort tại một snapshot. Trục thời gian có thứ tự nhưng không biến dữ liệu cắt ngang thành chuỗi tăng trưởng.")
    r.table("Repository theo năm tạo",["Năm","Số repo","Mean pop.","Median pop.","Median stars"],[
        [int(z.year),integer(z.n),number(z.mean_popularity,4),number(z.median_popularity,4),number(z.median_stars,1)]
        for z in x["cohorts"].itertuples()],[.7,1.1,1.4,1.5,1.8])
    r.p("Cohort 2026 có median popularity và stars tại snapshot cao hơn cohort 2024 trong dữ liệu hiện tại. Điều này có thể liên quan đến chủ đề, cơ chế chọn repository, tuổi và các yếu tố khác; không diễn giải rằng stars của cùng một repo đã tăng từ giá trị của 2024 lên giá trị của 2026.")
    r.p("Năm push cuối chỉ cho biết lần push gần nhất rơi vào năm nào. Số repository của nhóm năm 2026 không phải số commit trong năm 2026 và không phải số repository mới tạo. Để đo tăng trưởng thật cần thu thập cùng repo_id ở nhiều snapshot, giữ nhất quán mốc thời gian và tiêu chí lấy mẫu.")
    r.p("Các biểu đồ 21–25 ở phụ lục cung cấp hình, số liệu từng cohort và syntax. Đường năm tạo dùng created_at; đường năm push cuối dùng pushed_at. Năm không có quan sát không được tự xem là năm có 0 stars.")
    r.heading("11.1. Hướng kiểm tra tiếp theo",2)
    for txt in [
        "Bổ sung snapshot lặp lại: giữ stars/forks theo ngày hoặc tháng để tính chênh lệch và tốc độ tăng trong khoảng đo rõ ràng.",
        "Lấy mẫu rộng hơn nếu muốn khái quát cho GitHub, bao gồm repository có ít stars và các miền chủ đề khác.",
        "Ghi khóa dòng cho mọi ma trận mã hóa; thống nhất thời điểm đo feature và target; xác nhận nguồn contributors/ngày commit cuối.",
        "Khi Modeling, chia train/test theo owner hoặc thời gian nếu phù hợp mục tiêu; fit toàn bộ preprocessing chỉ trên phần train."
    ]:r.p(txt)

    r.heading("12. Kết luận theo câu hỏi nghiên cứu",new_page=True)
    answers=[
        ("RQ1 — Chất lượng và đại diện",f"Mẫu giữ {number(m['retention_pct'],2)}% dòng raw, khóa clean/features nhất quán. Điểm hạn chế lớn là điều kiện chọn stars, các cột đo thiếu hoàn toàn, nhiều repo chung owner và khoảng cách thời gian đo target–feature."),
        ("RQ2 — Trung tâm, độ trải, hình dạng","Các biến đếm như stars, dung lượng và commit có đuôi phải; median/IQR thường phù hợp hơn để mô tả repo điển hình. Mean/SD vẫn cần báo cáo để phản ánh quy mô và độ biến động. Log1p giúp đọc phần trung tâm mà không loại giá trị lớn."),
        ("RQ3 — Tương quan",f"Subscribers có liên hệ đơn điệu mạnh nhất trong danh sách đặc trưng được xét (Spearman {number(top.spearman,3)}). Hoạt động và dung lượng có liên hệ dương yếu hơn; tuổi có liên hệ âm. Không chuyển các hệ số này thành kết luận tác động hay nhân quả."),
        ("RQ4 — Khác biệt nhóm và chủ đề",f"Ngôn ngữ có khác biệt tổng thể về mean popularity nhưng hiệu ứng eta² chỉ {number(a['eta_squared']*100,3)}%. Topic có độ phủ cao; các nhãn AI/LLM xuất hiện nhiều trong mẫu, và các nhóm topic chồng lấn nhau."),
        ("RQ5 — Cấu hình repository",f"K-means đề xuất {cl['k']} cấu hình trong dải đã thử; nhóm có hoạt động gần đây, số topic và dung lượng cao hơn đi cùng popularity cao hơn. Nhãn cụm là mô tả, không là đánh giá chất lượng dự án."),
        ("RQ6 — Theo năm","Các khác biệt theo năm là so sánh cohort tại snapshot, chưa đo tăng trưởng của cùng repo. Cần dữ liệu dọc để kết luận tiến triển theo thời gian.")
    ]
    for title,text in answers:r.p(text,bold_prefix=title+".")
    r.heading("Điều không được suy diễn từ báo cáo",2)
    r.p("Không suy rộng trực tiếp cho toàn GitHub; không cho rằng ngôn ngữ, topic hoặc bật Wiki gây tăng popularity; không gọi vector TF-IDF 0 là thiếu dữ liệu chắc chắn; không dùng stars/forks để ‘giải thích độc lập’ target do chính chúng tạo ra; không gọi các biểu đồ cohort là tăng trưởng lịch sử.")
    r.p("Bản báo cáo đáp ứng việc viết diễn giải dựa trên dữ liệu và tích hợp hình/cú pháp. Hạn chế về đa dạng 25 loại biểu đồ so với yêu cầu học phần, nếu tiêu chí được hiểu theo số loại, đã được nêu rõ ở Mục 3 thay vì gắn nhãn hoàn thành không chính xác.")

    r.heading("13. Dashboard dùng để trình bày và tái lập",new_page=True)
    r.p("Dashboard là ứng dụng Streamlit chạy trên localhost và đọc dữ liệu trong project. Tám mục gồm Tổng quan, Chất lượng, Thống kê & chuẩn hóa, 25 biểu đồ, Chủ đề & văn bản, Tương quan, Gom nhóm & ANOVA và Kết luận. Bộ lọc chọn ngôn ngữ, giấy phép, khoảng popularity, năm tạo và topic; lựa chọn ngôn ngữ lấy từ toàn bộ dữ liệu nên không biến mất khi chọn một ngôn ngữ.")
    r.table("Nội dung phải thấy khi trình bày một biểu đồ",["Thành phần","Vai trò và cách dùng"],[
        ["Mục đích","Đặt câu hỏi cụ thể trước khi đọc hình."],
        ["Chú thích hình","Ghi trục, đơn vị, legend và ý nghĩa tỷ trọng khi cần."],
        ["Đọc hình và số liệu","Các con số được tính từ phạm vi đang chọn; tránh nhận xét chung chung."],
        ["Giải thích","Nêu phân phối/liên hệ nào tạo ra hình; phân biệt lý giải dữ liệu với nguyên nhân chưa kiểm chứng."],
        ["Phạm vi và nguồn","Ghi theo bộ lọc hay toàn mẫu; không lẫn kết quả sparse/scaler với bảng đã lọc."],
        ["Cú pháp vẽ chính","Hiện ngay bên dưới hình; mã đầy đủ có thể mở để xem chuẩn bị biến và gọi Matplotlib."]],[1.65,4.85])
    r.p("Đánh giá bản Dashboard trước cập nhật: đã có nhiều giải thích nhưng syntax mặc định bị thu gọn, nên người demo dễ hiểu nhầm là thiếu. Bản bàn giao đưa lệnh vẽ chính ra ngoài phần thu gọn, thêm chú thích lấy từ trục/legend và nút tải báo cáo Word. Bản Word là kết quả toàn mẫu lúc xuất; bộ lọc Dashboard không sửa nội dung file báo cáo.")
    r.p("Kiểm thử AppTest kiểm tra logic/widget, nhiều phạm vi mẫu và khả năng hiển thị syntax, không xác nhận bố cục CSS trên trình duyệt Windows. Phần kết quả kiểm thử chi tiết và các giới hạn xác nhận nằm trong KIEM_THU.md. Trước buổi trình bày cần mở Dashboard trên đúng máy sử dụng để kiểm tra phông chữ, kích thước cửa sổ và thao tác bộ lọc.")
    r.heading("Lệnh chạy từ thư mục analysis",2)
    r.code("python -m venv .venv\n.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n.\\.venv\\Scripts\\python.exe generate_eda_report.py\n.\\.venv\\Scripts\\python.exe -m streamlit run dashboard/app.py",size=10)
    r.p("Mọi đường dẫn runtime là tương đối theo project; không gắn với thư mục cá nhân. Notebook 09 có bước gọi script tạo báo cáo. Chạy script riêng vẫn tính lại số liệu trực tiếp mà không yêu cầu các bảng output cũ. Tài liệu nguồn preprocessing có thể chứa đường dẫn lịch sử; đó là provenance, không phải lệnh cần chạy.")

    r.heading("Phụ lục A. 25 biểu đồ, diễn giải và cú pháp",new_page=True)
    r.p("Danh mục dưới đây giữ định nghĩa của notebook 07. Mỗi mục có biểu đồ Matplotlib được vẽ lại từ toàn mẫu. Với histogram/scatter của biến đếm lệch mạnh, báo cáo dùng log1p cho trục X và ghi rõ; các thống kê đi kèm vẫn ở đơn vị gốc. Đây là chế độ hiển thị cũng có trên Dashboard.")
    r.table("Danh mục theo nhóm",["ID","Nhóm","Nội dung"],[
        ["01–05","Phân bố và độ trải","Popularity, dung lượng, commit 90 ngày, tổng commit, tuổi."],
        ["06–10","Tương quan","Dung lượng, hoạt động, tuổi, số topic, subscribers với popularity."],
        ["11–15","So sánh","Popularity trung bình theo ngôn ngữ, giấy phép, Issues, Wiki, README."],
        ["16–20","Thành phần tổng thể","Tỷ trọng repository theo năm nhóm đặc điểm định tính."],
        ["21–25","Theo thời gian","Cohort năm tạo và năm push cuối, với số repo/median target/stars."]],[.7,1.6,4.2])
    p=r.p("Cú pháp được trích từ chính hàm tạo hình trong app.py; phần rút gọn tập trung vào các lệnh Matplotlib. Các biến đầu vào và mã đầy đủ có trong Dashboard và mã nguồn. Syntax là để giải thích cách tạo hình, không thay thế việc giải thích số liệu.")
    r.note(p,"Matplotlib, ‘Axes class’, tài liệu các phương thức hist, scatter, bar, pie, plot, boxplot và imshow.","https://matplotlib.org/stable/api/axes_api.html","Matplotlib Axes")
    for spec in app.GALLERY_SPECS:
        item=app.make_gallery_chart(d,spec["id"],log_view=True)
        if item["fig"] is None:raise ValueError(f"Không tạo được biểu đồ {spec['id']}: {item['reading']}")
        r.heading(f"A{spec['id']:02d}. {item['title']}",new_page=True)
        r.p(spec["family"]+" • "+item["purpose"],size=11)
        fig=item["fig"]
        annotation=app.figure_annotation(fig)
        # Kích thước hình đủ lớn để đọc, dành chỗ cho giải thích và code cùng trang.
        r.figure(fig,f"chart_{spec['id']:02d}.png",item["title"],source,width=5.8)
        r.p(annotation+".",bold_prefix="Chú thích.",size=10)
        r.p(vietnamese_chart_text(item["reading"]),bold_prefix="Đọc số liệu.",size=10.5)
        r.p(vietnamese_chart_text(item["why"]),bold_prefix="Giải thích.",size=10.5)
        r.p("Các lệnh vẽ chính; mở mã đầy đủ trên Dashboard để xem chuẩn bị dữ liệu.",bold_prefix="Syntax.",size=10)
        r.code(app.compact_plot_syntax(item["syntax"]),size=8.5)
        # Lưu mã đầy đủ và bảng của từng hình để có thể kiểm tra/đối chiếu.
        (FIGURES/f"chart_{spec['id']:02d}_syntax.txt").write_text(item["syntax"],encoding="utf-8")
        if item["table"] is not None and not item["table"].empty:write_csv(item["table"],f"chart_{spec['id']:02d}")
    r.heading("Phụ lục B. Danh mục tái lập và nguồn",new_page=True)
    r.table("Các đầu ra của lần tạo báo cáo",["Đường dẫn trong analysis","Nội dung"],[
        ["outputs/reports/eda.docx","Báo cáo Word đầy đủ."],
        ["outputs/reports/REPORT.md","Tóm tắt phát hiện cho Dashboard và bàn giao."],
        ["outputs/reports/report_metrics.json","Số liệu kiểm tra, thời điểm xuất, SHA-256 dữ liệu nguồn."],
        ["outputs/reports/report_figures.csv","Danh mục hình và nguồn."],
        ["outputs/tables/report/","Bảng tính lại: thống kê, chủ đề, tương quan, ANOVA, cụm, cohort."],
        ["outputs/figures/report/","Hình báo cáo và syntax đầy đủ của 25 hình chính."],
        ["dashboard/app.py","Các hàm tính/vẽ dùng chung với report; ứng dụng trình bày."],
        ["src/00_config.ipynb … 09_summary.ipynb","Notebook EDA gốc, notebook 09 gọi tạo báo cáo Word."]],[3.2,3.3],font=10)
    r.heading("Tài liệu phương pháp",2)
    refs=[
        "Tài liệu học phần IE313: Bai03_Truc_quan.pdf; Bai04_Cong_cu_TQ.pdf (đặc biệt trang 4); Bai05_PT_Tham_do.pdf. Phạm vi áp dụng: nhóm trực quan, quy trình năm bước, thống kê mô tả và phân tích nhóm.",
        "SciPy. Tài liệu scipy.stats.f_oneway và scipy.stats.spearmanr. Đường dẫn được gắn tại chú thích chân trang trong các mục tương ứng.",
        "scikit-learn. Tài liệu StandardScaler và silhouette_score. Đường dẫn tại chú thích chân trang.",
        "Matplotlib. Tài liệu lớp Axes và các phương thức tạo biểu đồ. Đường dẫn tại Phụ lục A.",
        "Dữ liệu và manifest nội bộ của nhóm: danh mục có đường dẫn tương đối và SHA-256 trong report_metrics.json. Manifest mô tả nguồn/biến đổi; thông tin chưa kiểm chứng độc lập được nêu rõ trong báo cáo."
    ]
    for ref in refs:r.p(ref,size=11)
    r.doc.save(REPORTS/"eda.docx")
    pd.DataFrame(r.catalog).to_csv(REPORTS/"report_figures.csv",index=False,encoding="utf-8-sig")
    return r


def summary_markdown(x):
    n=len(x["d"]);m=x["metrics"];ds=x["desc"].set_index("variable");a=x["anova"];c=x["cluster"];top=x["corr"].iloc[0]
    return f"""# Báo cáo EDA — tóm tắt từ dữ liệu

Bản Word đầy đủ: `outputs/reports/eda.docx`. Tái tạo: `python generate_eda_report.py` từ thư mục `analysis`. Báo cáo toàn mẫu; bộ lọc Dashboard không thay đổi file Word.

## Quy mô và target

Raw có {integer(len(x['raw']))} dòng; clean/features có {integer(n)} repository, cùng tập `repo_id` duy nhất. Giữ lại {number(m['retention_pct'])}% mẫu. Manifest ghi {integer(m['removed_ids'])} trường hợp not_found; raw không đủ cột để kiểm chứng lý do từng trường hợp.

Popularity bằng trung bình rank phần trăm của stars và forks (tie method average). Median {number(ds.loc['popularity','median'],4)}, mean {number(ds.loc['popularity','mean'],4)}; mean gần 0,5 là tính chất của rank. Đây không phải xác suất thành công. Không xếp hạng lại target sau bộ lọc.

## Trung tâm, phân tán và hình dạng

Stars median {integer(ds.loc['star_count','median'])}, mean {number(ds.loc['star_count','mean'])}. Dung lượng median {integer(ds.loc['size_kb','median'])} KB, mean {number(ds.loc['size_kb','mean'])} KB, skewness {number(ds.loc['size_kb','skew'],2)}. Đuôi phải làm mean lớn hơn median; đọc đồng thời SD, IQR và ngoại lệ. Log1p nén đuôi; không loại repo chỉ vì giá trị lớn.

## Tương quan và khác biệt nhóm

{top.variable} có |Spearman| lớn nhất trong danh sách đặc trưng: {number(top.spearman,3)}. Đây là liên hệ quan sát, không là nhân quả. Stars/forks cấu thành target nên không xem như yếu tố giải thích độc lập.

ANOVA trên {integer(a['n'])} repo thuộc năm nhóm ngôn ngữ đông nhất: F = {number(a['F'],3)}, p = {pvalue(a['p'])}; eta² = {number(a['eta_squared'],6)} ({number(a['eta_squared']*100,3)}% biến thiên). Levene p = {number(a['Levene_p'],4)}; Welch p = {pvalue(a['Welch_p'])}. Hiệu ứng nhỏ; chưa hậu kiểm từng cặp, và độc lập theo owner chưa được xác nhận.

## Chủ đề và gom nhóm

{integer(m['topic_covered'])}/{integer(n)} repo có topic; {integer(m['topic_unique'])} nhãn khác nhau, {integer(m['topic_assignments'])} cặp repo–topic. Các nhóm đa nhãn chồng lấn nên tỷ lệ không cộng thành 100%. So sánh theo năm là cohort tại snapshot.

K-means trên tuổi, số topic, commit 90 ngày và dung lượng, sau log1p + StandardScaler, chọn K = {c['k']} trong dải 2–6. Silhouette {number(m['cluster_silhouette'],4)}; PCA hai chiều giữ {number(c['variance']*100,2)}% phương sai. Target không tham gia fit; nhãn cụm chỉ mô tả cấu hình.

## Giới hạn cần nói khi demo

- Mẫu có stars tối thiểu {integer(x['c'].star_count.min())}, không đại diện toàn GitHub.
- Enrichment muộn hơn snapshot target khoảng {number(m['enrichment_delay_min_days'],2)} ngày; cần thống nhất mốc đo khi Modeling.
- {number(m['multi_owner_repos']/n*100,2)}% repo thuộc owner có nhiều repo; không mặc định quan sát độc lập.
- Các ma trận sparse thiếu khóa dòng: chỉ dùng tần suất cột/toàn mẫu, không nối với target theo vị trí.
- Các file scaler được fit toàn mẫu cho EDA; mô hình cần fit preprocessing trong từng fold train.
- Dữ liệu không có chuỗi stars lặp theo repo: đường theo năm không phải tăng trưởng lịch sử.
- Bộ 25 hình giữ notebook 07, gồm năm dạng chính; không tương đương 25 kiểu đồ họa khác nhau.

## Minh chứng và tái lập

Số liệu chi tiết: `outputs/tables/report/`. Hình: `outputs/figures/report/`. Kiểm tra nguồn: `outputs/reports/report_metrics.json`. Dashboard có mục đích, chú thích, diễn giải số liệu và cú pháp vẽ hiện ngay dưới từng hình; mã đầy đủ có thể mở rộng.
"""


def main():
    for path in (REPORTS,TABLES,FIGURES):path.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"axes.labelsize":10})
    print("Đọc dữ liệu, kiểm tra khóa và tính lại thống kê…",flush=True)
    app=load_dashboard();x=compute(app)
    print("Tạo báo cáo Word và các hình Matplotlib…",flush=True)
    result=build(app,x)
    (REPORTS/"REPORT.md").write_text(summary_markdown(x),encoding="utf-8")
    print(f"Đã tạo: outputs/reports/eda.docx | {result.figure_no} hình | {result.table_no} bảng | {result.note_no} chú thích nguồn.",flush=True)


if __name__ == "__main__":
    main()
