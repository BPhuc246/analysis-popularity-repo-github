"""Demo Streamlit: nhập metadata repository và nhận Popularity Score dự đoán.

Chạy từ thư mục gốc models/:
    streamlit run demo/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.packaging import load_bundle  # noqa: E402
from src.predict import predict_repository  # noqa: E402


@st.cache_resource
def get_bundle():
    return load_bundle()


st.set_page_config(page_title="Dự đoán độ phổ biến GitHub Repository", layout="wide")
st.title("Dự đoán độ phổ biến GitHub Repository")
st.caption(
    "Điểm dự đoán là mức phổ biến tương đối (Stars & Forks) tại thời điểm thu thập dữ liệu. "
    "Không phải dự báo số Stars hay tăng trưởng trong tương lai."
)

with st.form("repo_form"):
    left, right = st.columns(2)
    with left:
        primary_language = st.text_input("Ngôn ngữ chính", "Python")
        languages = st.text_input("Các ngôn ngữ (phân tách bằng dấu phẩy)", "Python")
        topics = st.text_input("Topics (phân tách bằng dấu phẩy)", "")
        license_key = st.text_input("License key", "mit")
        default_branch = st.text_input("Default branch", "main")
        created_at = st.date_input("Ngày tạo repository")
        pushed_at = st.date_input("Lần push gần nhất")
    with right:
        description = st.text_area("Mô tả", "")
        read_me = st.text_area("README (tùy chọn)", "", height=150)
        open_issues = st.number_input("Số open issues", min_value=0, value=0)
        size_kb = st.number_input("Kích thước (KB)", min_value=0, value=1000)
        has_issues = st.checkbox("Bật Issues", value=True)
        has_wiki = st.checkbox("Bật Wiki", value=False)
    submitted = st.form_submit_button("Dự đoán")

if submitted:
    repo = {
        "primary_language": primary_language,
        "languages": languages,
        "topics": topics,
        "license_key": license_key,
        "default_branch": default_branch,
        "created_at": created_at.isoformat(),
        "pushed_at": pushed_at.isoformat(),
        "description": description,
        "read_me": read_me,
        "open_issues_count": open_issues,
        "size_kb": size_kb,
        "has_issues": has_issues,
        "has_wiki": has_wiki,
    }
    try:
        result = predict_repository(repo, bundle=get_bundle())
    except FileNotFoundError:
        st.error("Chưa có model. Hãy chạy scripts/run_pipeline.py trước.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Popularity Score dự đoán", f"{result['popularity_score']:.3f}")
        c2.metric("Mức phổ biến", result["level"])
        c3.metric("Mô hình", result["model"])
        for w in result["warnings"]:
            st.warning(w)
        st.subheader("Các feature đóng góp lớn nhất (toàn cục)")
        st.dataframe(pd.DataFrame(result["top_features"]), hide_index=True)
