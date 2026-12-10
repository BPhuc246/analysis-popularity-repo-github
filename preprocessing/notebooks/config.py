
from pathlib import Path

# Project root: analysis-popularity-github-repository/
ROOT = Path(__file__).resolve().parents[1]

# Data
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_PATH = RAW_DIR / "github_repos_chua_chuan_hoa_raw.csv"
RAW_V2_PATH = RAW_DIR / "github_repos_chua_chuan_hoa_raw_v2.csv"
SAMPLE_V2_PATH = RAW_DIR / "github_repos_chua_chuan_hoa_raw_v2_sample.csv"

CHECKPOINT_PATH = PROCESSED_DIR / "enrichment_checkpoint.csv"
CLEAN_PATH = PROCESSED_DIR / "github_clean.csv"
FEATURES_PATH = PROCESSED_DIR / "github_features.csv"
MANIFEST_PATH = PROCESSED_DIR / "feature_manifest.json"

EDA_DIR = PROCESSED_DIR / "eda"
EDA_PATH = PROCESSED_DIR / "eda_report.csv"

# Outputs
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "saved_model"


# ---- Huấn luyện ----
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_ITER = 20
TARGET_VERSION = "popularity_v1"
R2_THRESHOLD = 0.7        # mục tiêu: CV R² > 0.7 (càng gần 1 càng tốt)
MAE_THRESHOLD = 0.3       # mục tiêu: CV MAE < 0.3 (càng gần 0 càng tốt)
TOP_K = 5
BIN_COUNT = 5             # số bin khi chuyển biến số thành phân loại (Bai02)

# ---- Bổ sung dữ liệu GitHub ----
GRAPHQL_BATCH_SIZE = 25
GRAPHQL_WORKERS = 3
GRAPHQL_MIN_REMAINING = 50
NOT_FOUND = "not_found"
OK = "ok"
ERROR = "error"

NEW_GITHUB_COLS = [
    "subscribers_count", "closed_issues_count", "total_issues_count",
    "open_pull_requests_count", "closed_pull_requests_count", "merged_pull_requests_count",
    "commits_last_30_days", "commits_last_90_days", "total_commits_count",
    "total_contributors_count", "total_releases_count",
]
DATE_COLS = ["created_at", "updated_at", "pushed_at", "collected_at",
             "last_commit_date", "enrichment_collected_at"]

# ---- Nhóm feature ----
RAW_COUNT_COLS = [
    "size_kb", "open_issues_count", "subscribers_count", "closed_issues_count",
    "total_issues_count", "open_pull_requests_count", "closed_pull_requests_count",
    "merged_pull_requests_count", "commits_last_30_days", "commits_last_90_days",
    "total_commits_count", "total_contributors_count", "total_releases_count",
]
DERIVED_NUM_COLS = [
    "repo_age_days", "days_since_last_push", "days_since_last_commit", "commit_rate_90d",
    "issue_close_ratio", "pr_merge_ratio", "description_length",
    "num_languages", "num_topics", "readme_present",
]
BIN_COLS = ["repo_age_days", "days_since_last_push"]     # Bai02 mục 5: chuyển thành bin
POLY_COLS = ["repo_age_days", "days_since_last_push", "commit_rate_90d",
             "issue_close_ratio", "num_topics", "num_languages"]  # Bai06 mục 5
BINARY_COLS = ["has_issues", "has_wiki"]
CAT_COLS = ["primary_language", "license_key"]
LANG_COL = "languages_list"
TOPIC_COL = "topics_text"

FORBIDDEN_FEATURES = {
    "star_count", "forks_count", "star-bin", "fork-bin", "popularity",
    "repo_id", "owner", "repo_name", "full_name", "watchers_count",
    "created_at", "updated_at", "pushed_at", "collected_at", "last_commit_date",
    "enrichment_collected_at", "enrichment_error", "enrichment_status",
    "languages", "topics", "description", "read_me", "default_branch",
}

# ---- Chuẩn hóa và TF-IDF (Hướng dẫn chuẩn hóa) ----
SCALER_CHOICES = ["none", "standard", "robust", "minmax"]
DEFAULT_SCALER = "standard"
LANGUAGE_CHOICES = ["multihot", "tfidf"]
DEFAULT_LANGUAGE = "multihot"
TOPICS_MAX_FEATURES = 1000
LANGUAGES_MAX_FEATURES = 300
DESCRIPTION_MAX_FEATURES = 2000
TREE_TOPICS_MAX_FEATURES = 300    # mô hình cây: TF-IDF topics dense, giới hạn để tránh chậm và tốn RAM
