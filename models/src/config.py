"""Cấu hình trung tâm của dự án. Mọi tham số điều chỉnh đều nằm ở đây."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- Đường dẫn dữ liệu ----
DATA_RAW = ROOT / "data" / "raw" / "github_repos_chua_chuan_hoa_raw.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "chuyen_doi_pha_loai"
DATASET_FILES = {
    "minmax": "minmax_github_repos_binned.csv",
    "scale": "scale_github_repos_binned.csv",   # phép scaling cần xác minh (tự suy luận trong data_validation)
    "zscore": "zscore_github_repos_binned.csv",
}

# ---- Đầu ra, khớp cấu trúc bàn giao (mục 8 kế hoạch) ----
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"
SAVED_MODEL_DIR = ROOT / "saved_model"
REPORT_DIR = ROOT / "report"

# ---- Thiết lập thực nghiệm ----
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
PERMUTATION_REPEATS = 10
USE_GROUP_SPLIT = False     # True: GroupShuffleSplit theo owner (kiểm tra tổng quát hóa sang owner mới)
USE_TEXT_TFIDF = False      # True: thêm TF-IDF trên topics
USE_UPDATED_AT = False      # False: updated_at đổi khi repo có hoạt động/star -> rủi ro leakage
TFIDF_MAX_FEATURES = 200
MIN_CATEGORY_FREQ = 20
MAX_POLY_DEGREE = 3

# ---- Cột ----
TARGET_COL = "popularity_score"
STAR_COL = "star_count"
FORK_COL = "forks_count"
ID_COL = "repo_id"
ID_COLS = ["repo_id", "owner", "repo_name", "full_name"]          # định danh: không dùng làm feature
TARGET_SOURCE_COLS = ["star_count", "forks_count"]                # tạo target: không được vào X
EXPECTED_RAW_COLS = ID_COLS + TARGET_SOURCE_COLS + [
    "primary_language", "languages", "description", "read_me", "topics",
    "created_at", "updated_at", "pushed_at", "collected_at",
    "open_issues_count", "size_kb", "has_issues", "has_wiki", "license_key", "default_branch",
]

NUMERIC_FEATURES = [
    "repo_age_days", "days_since_push",
    "log_description_length", "log_readme_length",
    "num_topics", "num_languages",
    "log_open_issues", "log_size_kb",
    "has_issues", "has_wiki",
]
if USE_UPDATED_AT:
    NUMERIC_FEATURES.append("days_since_update")
CATEGORICAL_FEATURES = ["primary_language", "license_key", "default_branch"]
TEXT_FEATURE = "topics_text"


def is_binned_column(name: str) -> bool:
    """Nhận diện cột star-bin / fork-bin trong các dataset đã phân loại."""
    return re.search("bin", name, flags=re.IGNORECASE) is not None


def feature_columns() -> list[str]:
    """Danh sách feature đưa vào mô hình (theo cấu hình hiện tại)."""
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    if USE_TEXT_TFIDF:
        cols.append(TEXT_FEATURE)
    return cols
