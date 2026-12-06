"""Giai đoạn 1 (tiếp) và Giai đoạn 2 – Chất lượng dữ liệu và tạo biến dẫn xuất.

Chất lượng (D1): missing %, số âm, boolean không nhất quán, ngày sai định dạng, thứ tự thời gian sai,
list hỏng, phân loại không đồng nhất (khoảng trắng, hoa/thường), nhóm hiếm, data dictionary.
Biến dẫn xuất (Giai đoạn 2): repo_age_days, days_since_push, days_since_update, created_year/month,
language_count, topic_count, has_readme, star_percentile.

Không sửa đè raw: mọi thay đổi ghi vào analysis_dataset.csv và bảng nhật ký.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_processed, read_raw, save_table, save_text  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.parsing import clean_text, parse_bool, parse_list  # noqa: E402

log = get_logger("02_data_quality")

DICTIONARY = {
    "repo_id": ("định danh repository", "-", "định danh"),
    "owner": ("chủ sở hữu repository", "-", "định danh"),
    "repo_name": ("tên repository", "-", "định danh"),
    "full_name": ("owner/repo_name", "-", "định danh"),
    "primary_language": ("ngôn ngữ chính", "nhãn", "phân loại"),
    "languages": ("danh sách ngôn ngữ (dạng dict/list)", "list", "phân loại/đếm"),
    "description": ("mô tả repository", "văn bản", "văn bản"),
    "read_me": ("nội dung README", "văn bản", "văn bản"),
    "topics": ("danh sách topic", "list", "phân loại/đếm"),
    "created_at": ("thời điểm tạo", "UTC", "thời gian"),
    "updated_at": ("thời điểm cập nhật metadata", "UTC", "thời gian (không phải lịch sử)"),
    "pushed_at": ("thời điểm push gần nhất", "UTC", "thời gian"),
    "collected_at": ("thời điểm thu thập snapshot", "UTC", "thời gian snapshot"),
    "open_issues_count": ("số issue đang mở", "đếm", "quy mô/hoạt động"),
    "size_kb": ("kích thước repository", "KB", "quy mô"),
    "has_issues": ("bật Issues", "boolean", "cấu hình"),
    "has_wiki": ("bật Wiki", "boolean", "cấu hình"),
    "license_key": ("mã giấy phép", "nhãn", "phân loại"),
    "default_branch": ("nhánh mặc định", "nhãn", "cấu hình"),
    "star_count": ("số sao (chỉ số popularity chính)", "đếm", "popularity"),
    "forks_count": ("số fork (popularity bổ sung)", "đếm", "popularity"),
}


def missing_and_dictionary(df: pd.DataFrame) -> None:
    miss = pd.DataFrame({"column": df.columns, "missing_count": df.isna().sum().values})
    miss["missing_pct"] = (100 * miss["missing_count"] / len(df)).round(3)
    save_table(miss, "missing_report.csv")
    dd = []
    for c in df.columns:
        meaning, unit, role = DICTIONARY.get(c, ("(chưa có mô tả)", "-", "khác"))
        dd.append({"column": c, "dtype": str(df[c].dtype), "meaning": meaning, "unit": unit,
                   "role": role, "missing_pct": round(100 * df[c].isna().mean(), 3),
                   "n_unique": int(df[c].nunique(dropna=True))})
    save_table(pd.DataFrame(dd), "data_dictionary.csv")


def invalid_values(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in cfg.RAW_COUNT_COLS:
        num = pd.to_numeric(raw[c], errors="coerce")
        rows.append({"check": "số âm", "column": c, "count": int((num < 0).sum())})
        rows.append({"check": "không phải số", "column": c, "count": int(raw[c].notna().sum() - num.notna().sum())})
    for c in cfg.BOOL_COLS:
        bad = sum(1 for v in raw[c] if not parse_bool(v)[1])
        rows.append({"check": "boolean không nhất quán", "column": c, "count": bad})
    for c in cfg.TIME_COLS:
        ts = pd.to_datetime(raw[c], utc=True, errors="coerce")
        rows.append({"check": "ngày không đọc được", "column": c, "count": int((raw[c].notna() & ts.isna()).sum())})
    ts = {c: pd.to_datetime(raw[c], utc=True, errors="coerce") for c in cfg.TIME_COLS}
    rows.append({"check": "created_at > collected_at", "column": "-",
                 "count": int((ts["created_at"] > ts["collected_at"]).sum())})
    rows.append({"check": "pushed_at < created_at", "column": "-",
                 "count": int((ts["pushed_at"] < ts["created_at"]).sum())})
    rows.append({"check": "pushed_at > collected_at", "column": "-",
                 "count": int((ts["pushed_at"] > ts["collected_at"]).sum())})
    rows.append({"check": "updated_at > collected_at", "column": "-",
                 "count": int((ts["updated_at"] > ts["collected_at"]).sum())})
    for c in cfg.LIST_COLS:
        bad = sum(1 for v in raw[c] if not parse_list(v)[1])
        rows.append({"check": "list hỏng không parse được", "column": c, "count": bad})
    readme_text = raw["read_me"].dropna().astype(str)
    rows.append({"check": "read_me chỉ có khoảng trắng (không tính ô trống)", "column": "read_me",
                 "count": int(readme_text.str.strip().eq("").sum())})
    rows.append({"check": "read_me trống (NaN)", "column": "read_me", "count": int(raw["read_me"].isna().sum())})
    rows.append({"check": "primary_language rỗng", "column": "primary_language",
                 "count": int(raw["primary_language"].isna().sum())})
    out = pd.DataFrame(rows)
    save_table(out, "invalid_values_report.csv")
    for _, r in out[out["count"] > 0].iterrows():
        log.warning("%s | %s | %d", r["check"], r["column"], r["count"])
    return out


def normalize_categories(df: pd.DataFrame) -> tuple:
    """Bỏ khoảng trắng; gộp biến thể hoa/thường về cách viết xuất hiện nhiều nhất. Ghi lại mọi thay đổi."""
    changes = []
    for col in cfg.CAT_COLS:
        cleaned = df[col].map(clean_text)
        changes_whitespace = int((df[col].astype(str) != cleaned).sum() - df[col].isna().sum())
        counts = cleaned.value_counts()
        canonical = {}
        for spelling, n in counts.items():
            key = spelling.lower()
            best = canonical.get(key)
            if best is None or counts[best] < n:
                canonical[key] = spelling
        mapping = {s: canonical[s.lower()] for s in counts.index if canonical[s.lower()] != s}
        for src, dst in mapping.items():
            changes.append({"column": col, "from": src, "to": dst, "rows_affected": int(counts[src])})
        df[col] = cleaned.map(lambda v, m=mapping: m.get(v, v))
        changes.append({"column": col, "from": "(khoảng trắng thừa)", "to": "(đã trim)",
                        "rows_affected": max(changes_whitespace, 0)})
    log_df = pd.DataFrame(changes)
    save_table(log_df, "category_normalization_log.csv")
    log.info("Số thay đổi phân loại (gộp hoa/thường và trim): %d", len(log_df))
    return df, log_df


def build_analysis_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    n0 = len(raw)
    df = raw.loc[~raw[cfg.ID_COL].duplicated(keep="first")].copy()
    log.info("Bỏ %d hàng trùng repo_id; còn %d repo.", n0 - len(df), len(df))

    for c in cfg.TIME_COLS:
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    for c in cfg.RAW_COUNT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    neg = (df[cfg.RAW_COUNT_COLS] < 0).any(axis=1)
    df["invalid_count_flag"] = neg.astype(int)
    for c in cfg.RAW_COUNT_COLS:
        df.loc[df[c] < 0, c] = np.nan
    log.info("Số hàng có số đếm âm (đặt NaN, có cờ): %d", int(neg.sum()))

    def days(a, b):
        d = (df[a] - df[b]).dt.total_seconds() / 86400
        return d.where(d >= 0)

    df["repo_age_days"] = days("collected_at", "created_at")
    df["days_since_push"] = days("collected_at", "pushed_at")
    df["days_since_update"] = days("collected_at", "updated_at")
    df["time_order_flag"] = (((df["collected_at"] - df["created_at"]).dt.total_seconds() < 0)
                             | ((df["pushed_at"] - df["created_at"]).dt.total_seconds() < 0)).astype(int)

    lang_parsed = df["languages"].map(parse_list)
    topic_parsed = df["topics"].map(parse_list)
    df["language_count"] = [len(t[0]) if t[1] else np.nan for t in lang_parsed]
    df["topic_count"] = [len(t[0]) if t[1] else np.nan for t in topic_parsed]
    df["topics_clean"] = ["|".join(t[0]) if t[1] else "" for t in topic_parsed]
    df["list_malformed_flag"] = [int(not a[1] or not b[1]) for a, b in zip(lang_parsed, topic_parsed)]

    df["description_length"] = df["description"].fillna("").astype(str).str.len()
    df["readme_length"] = df["read_me"].fillna("").astype(str).str.strip().str.len()
    df["has_readme"] = df["readme_length"] > 0

    for c in cfg.BOOL_COLS:
        parsed = df[c].map(parse_bool)
        df[c] = [p[0] for p in parsed]
        df[c] = df[c].astype("boolean")

    df, _ = normalize_categories(df)
    lic_counts = df["license_key"].value_counts()
    df["license_group"] = np.where(df["license_key"].map(lic_counts) >= cfg.MIN_GROUP_SIZE,
                                   df["license_key"], "Khác (nhóm hiếm)")
    lang_counts = df["primary_language"].value_counts()
    df["language_group"] = np.where(df["primary_language"].map(lang_counts) >= cfg.MIN_GROUP_SIZE,
                                    df["primary_language"], "Khác (nhóm hiếm)")
    rules = pd.DataFrame([
        {"column": "primary_language", "rule": f"giữ nếu n >= {cfg.MIN_GROUP_SIZE}, còn lại 'Khác (nhóm hiếm)'",
         "groups_kept": int((lang_counts >= cfg.MIN_GROUP_SIZE).sum()),
         "groups_merged": int((lang_counts < cfg.MIN_GROUP_SIZE).sum()),
         "rows_merged": int(lang_counts[lang_counts < cfg.MIN_GROUP_SIZE].sum())},
        {"column": "license_key", "rule": f"giữ nếu n >= {cfg.MIN_GROUP_SIZE}, còn lại 'Khác (nhóm hiếm)'",
         "groups_kept": int((lic_counts >= cfg.MIN_GROUP_SIZE).sum()),
         "groups_merged": int((lic_counts < cfg.MIN_GROUP_SIZE).sum()),
         "rows_merged": int(lic_counts[lic_counts < cfg.MIN_GROUP_SIZE].sum())},
    ])
    save_table(rules, "rare_category_rules.csv")

    for new, src in [("log_stars", "star_count"), ("log_forks", "forks_count"),
                     ("log_open_issues", "open_issues_count"), ("log_size_kb", "size_kb")]:
        d = df[src]
        df[new] = np.log1p(d.where(d >= 0))

    valid_pop = df["star_count"].notna() & df["forks_count"].notna()
    df["analysis_valid"] = valid_pop.astype(int)
    df["star_percentile"] = df["star_count"].rank(pct=True, method="average") * 100
    df["fork_percentile"] = df["forks_count"].rank(pct=True, method="average") * 100
    df["created_year"] = df["created_at"].dt.year
    df["created_month"] = df["created_at"].dt.month
    df["created_quarter"] = df["created_at"].dt.to_period("Q").astype(str)

    definitions = pd.DataFrame([
        ("repo_age_days", "(collected_at − created_at)/86400", "ngày; âm -> NaN", "tuổi repo tại snapshot"),
        ("days_since_push", "(collected_at − pushed_at)/86400", "ngày; âm -> NaN", "thời gian từ lần push gần nhất"),
        ("days_since_update", "(collected_at − updated_at)/86400", "ngày", "không phải lịch sử hoạt động"),
        ("created_year / created_month", "năm/tháng của created_at (UTC)", "số nguyên", "phân tích cohort"),
        ("language_count", "số phần tử trong languages (parse an toàn)", "số", "NaN nếu chuỗi hỏng"),
        ("topic_count", "số phần tử trong topics (không đếm chuỗi JSON như 1 topic)", "số", "NaN nếu hỏng"),
        ("has_readme", "read_me không rỗng sau khi trim", "boolean", "xác minh bằng readme_length"),
        ("star_percentile", "percentile của star_count trong tập (0–100)", "phần trăm", "chỉ mô tả thứ hạng; không dùng làm feature giải thích stars"),
        ("language_group / license_group", "nhóm hiếm (< MIN_GROUP_SIZE) gom thành 'Khác (nhóm hiếm)'", "nhóm", "xem rare_category_rules.csv"),
        ("log_stars, log_forks, log_open_issues, log_size_kb", "log1p của biến đếm không âm", "log đơn vị", "dùng để trực quan/kiểm định"),
        ("analysis_valid", "có star_count và forks_count", "0/1", "điều kiện cho phân tích popularity"),
    ], columns=["variable", "definition", "unit", "note"])
    save_table(definitions, "derived_variable_definitions.csv")
    return df


def bin_check(raw: pd.DataFrame) -> None:
    """Chỉ kiểm chứng cột *_bin của file chuẩn hóa; không dùng để diễn giải."""
    rows = []
    for version, path in cfg.PROCESSED_FILES.items():
        try:
            proc = read_processed(version)
        except FileNotFoundError:
            continue
        for col in [c for c in proc.columns if "bin" in c.lower()]:
            src = cfg.STAR_COL if "star" in col.lower() else cfg.FORK_COL
            m = raw.drop_duplicates(cfg.ID_COL)[[cfg.ID_COL, src]].merge(
                proc.drop_duplicates(cfg.ID_COL)[[cfg.ID_COL, col]], on=cfg.ID_COL)
            for lab, g in m.groupby(col):
                rows.append({"version": version, "column": col, "label": lab, "n": len(g),
                             "raw_min": g[src].min(), "raw_max": g[src].max(),
                             "note": "nhãn không có metadata; không suy đoán ý nghĩa; không dùng làm feature"})
    if rows:
        save_table(pd.DataFrame(rows), "bin_check.csv")


def write_quality_notes(raw: pd.DataFrame, df: pd.DataFrame, invalid: pd.DataFrame) -> None:
    lines = [
        "# Ghi chú chất lượng dữ liệu (tự sinh từ kết quả kiểm tra)",
        "",
        f"- Số hàng raw: **{len(raw):,}**; số repo sau khi bỏ trùng repo_id: **{len(df):,}**.",
        f"- Số repo có stars và forks hợp lệ (dùng cho phân tích popularity): **{int(df['analysis_valid'].sum()):,}**.",
        f"- Số hàng có số đếm âm (đã đặt NaN): **{int(df['invalid_count_flag'].sum()):,}**.",
        f"- Số hàng có thứ tự thời gian bất thường (cờ time_order_flag): **{int(df['time_order_flag'].sum()):,}**.",
        f"- Số hàng có list hỏng (cờ list_malformed_flag): **{int(df['list_malformed_flag'].sum()):,}**.",
        "",
        "## Kiểm tra không hợp lệ",
        "",
        "```",
        invalid.to_string(index=False),
        "```",
        "",
        "Snapshot: collected_at mô tả thời điểm thu thập. updated_at và pushed_at là mốc gần nhất, không phải lịch sử. "
        "Không suy ra stars/forks tăng theo thời gian từ dữ liệu này.",
        "",
        "Cột *_bin và giá trị đã chuẩn hóa không được dùng để diễn giải số lượng thực tế.",
    ]
    save_text("\n".join(lines) + "\n", "data_quality_notes.md")


def main() -> None:
    raw = read_raw()
    missing_and_dictionary(raw)
    invalid = invalid_values(raw)
    df = build_analysis_dataset(raw)
    df_out = df.copy()
    for c in cfg.TIME_COLS:
        df_out[c] = df_out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df_out.to_csv(cfg.ANALYSIS_DATASET, index=False, encoding="utf-8")
    bin_check(raw)
    write_quality_notes(raw, df, invalid)
    log.info("Đã lưu analysis_dataset.csv: %d repo, %d cột", len(df), df.shape[1])
    log.info("Hoàn tất 02_data_quality")


if __name__ == "__main__":
    main()
