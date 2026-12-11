"""Cấu hình dùng chung. Mọi đường dẫn tính từ vị trí file (pathlib), không hard-code máy cá nhân.

Thư mục `analysis/` là thư mục chính: chứa code, dữ liệu (data/) và kết quả (outputs/).
"""
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR  # toàn bộ dự án nằm trong analysis/

DATA_DIR = ANALYSIS_DIR / "data"
RAW_FILE = DATA_DIR / "raw" / "github_clean.csv"
PROCESSED_FILES = {v: DATA_DIR / "processed" / "chuan_hoa" / f"eda_numeric_{v}.csv" for v in ("raw", "log1p", "minmax", "zscore", "robust")}

OUTPUT_DIR = ANALYSIS_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = DATA_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = REPORT_DIR / "logs"
for _d in (FIG_DIR, TABLE_DIR, REPORT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ANALYSIS_DATASET = TABLE_DIR / "analysis_dataset.csv"

# ---- Tham số ----
RANDOM_STATE = 42
ALPHA = 0.05
MIN_GROUP_SIZE = 30          # cỡ mẫu tối thiểu của một nhóm được đưa vào so sánh/kiểm định
TOP_N = 8                    # số nhóm hiển thị tối đa ở biểu đồ so sánh
SAMPLE_N = 2000             # số điểm tối đa cho scatter/KDE/silhouette
DPI = 200
CLUSTER_K_RANGE = range(2, 9)

# ---- Nhóm cột (theo mục 2 của hướng dẫn) ----
ID_COL = "repo_id"
NAME_COL = "full_name"
ID_COLS = ["repo_id", "owner", "repo_name", "full_name"]
TIME_COLS = ["created_at", "updated_at", "pushed_at", "collected_at"]
RAW_COUNT_COLS = ["star_count", "forks_count", "open_issues_count", "size_kb"]
CAT_COLS = ["primary_language", "license_key", "default_branch"]
BOOL_COLS = ["has_issues", "has_wiki"]
LIST_COLS = ["languages", "topics"]
TEXT_COLS = ["description", "read_me"]
EXPECTED_COLS = ID_COLS + TIME_COLS + RAW_COUNT_COLS + CAT_COLS + BOOL_COLS + LIST_COLS + TEXT_COLS

STAR_COL = "star_count"
FORK_COL = "forks_count"

# Biến số dùng trong thống kê (lấy từ raw và biến dẫn xuất)
ANALYSIS_NUMERIC = [
    "star_count", "forks_count", "open_issues_count", "size_kb",
    "repo_age_days", "days_since_push", "days_since_update",
    "language_count", "topic_count", "description_length", "readme_length",
]
CLUSTER_FEATURES = ["repo_age_days", "days_since_push", "language_count",
                    "topic_count", "open_issues_count", "size_kb"]   # không có stars/forks

ENRICHMENT_NUMERIC = ["subscribers_count", "closed_issues_count", "total_issues_count", "open_pull_requests_count", "closed_pull_requests_count", "merged_pull_requests_count", "commits_last_30_days", "commits_last_90_days", "total_commits_count", "total_contributors_count", "total_releases_count"]
ANALYSIS_NUMERIC += ENRICHMENT_NUMERIC
