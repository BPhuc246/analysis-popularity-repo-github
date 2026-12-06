"""Giai đoạn 1 – Nạp dữ liệu và kiểm tra cấu trúc (Deliverable D1, phần tổng quan).

- Đọc raw và ba file chuẩn hóa; in head, tail, sample, shape, info, dtypes.
- Kiểm tra repo_id trùng; xác định một hàng có đại diện một repository hay không.
- Đối chiếu từng file chuẩn hóa với raw theo repo_id: số hàng, thứ tự, null, phép biến đổi.
- Không gộp ba file chuẩn hóa thành một dataset; mỗi file được đối chiếu riêng.
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402
from utils.data_io import read_processed, read_raw, save_table  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.stats_tests import infer_transform  # noqa: E402

log = get_logger("01_load_validate")


def overview(raw: pd.DataFrame) -> None:
    log.info("Shape raw: %s", raw.shape)
    log.info("Head:\n%s", raw.head().to_string())
    log.info("Tail:\n%s", raw.tail().to_string())
    log.info("Sample (5 dòng, random_state=%d):\n%s", cfg.RANDOM_STATE,
             raw.sample(min(5, len(raw)), random_state=cfg.RANDOM_STATE).to_string())
    buf = io.StringIO()
    raw.info(buf=buf)
    log.info("info():\n%s", buf.getvalue())
    log.info("dtypes:\n%s", raw.dtypes.to_string())
    save_table(pd.DataFrame({"column": raw.columns, "dtype": raw.dtypes.astype(str).values}), "dtypes_raw.csv")
    save_table(raw.head(20), "head_raw.csv")
    save_table(raw.tail(20), "tail_raw.csv")
    save_table(raw.sample(min(50, len(raw)), random_state=cfg.RANDOM_STATE), "sample_raw.csv")
    save_table(raw.describe(include="all").T, "describe_all_raw.csv", index=True)
    missing_cols = [c for c in cfg.EXPECTED_COLS if c not in raw.columns]
    if missing_cols:
        log.warning("Thiếu cột bắt buộc: %s", missing_cols)
    else:
        log.info("Đủ %d cột bắt buộc.", len(cfg.EXPECTED_COLS))


def duplicates(raw: pd.DataFrame) -> None:
    dup_id = raw[raw[cfg.ID_COL].duplicated(keep=False)].sort_values(cfg.ID_COL)
    n_dup_rows = int(raw[cfg.ID_COL].duplicated().sum())
    log.info("repo_id trùng (số hàng thừa): %d; số repo_id bị trùng: %d", n_dup_rows, dup_id[cfg.ID_COL].nunique())
    name_dup = int(raw[cfg.NAME_COL].duplicated().sum()) if cfg.NAME_COL in raw.columns else 0
    full_dup = int(raw.duplicated().sum())
    log.info("full_name trùng: %d; hàng trùng hoàn toàn: %d", name_dup, full_dup)
    save_table(dup_id.head(500), "duplicate_repo_id_rows.csv")
    summary = pd.DataFrame([
        {"check": "hàng thừa do repo_id trùng", "value": n_dup_rows},
        {"check": "repo_id bị trùng (số giá trị)", "value": int(dup_id[cfg.ID_COL].nunique())},
        {"check": "full_name trùng", "value": name_dup},
        {"check": "hàng trùng hoàn toàn", "value": full_dup},
        {"check": "số repo sau khi giữ bản đầu tiên", "value": int(raw[cfg.ID_COL].nunique())},
    ])
    save_table(summary, "duplicate_report.csv")


def reconcile(raw: pd.DataFrame) -> None:
    """Đối chiếu từng file chuẩn hóa với raw theo repo_id."""
    rows, transforms, bins = [], [], []
    for version in cfg.PROCESSED_FILES:
        try:
            proc = read_processed(version)
        except FileNotFoundError as exc:
            log.error("%s", exc)
            rows.append({"version": version, "check": "file tồn tại", "value": "không", "status": "FAIL"})
            continue
        n_proc, n_raw = len(proc), len(raw)
        rows.append({"version": version, "check": "số hàng", "value": f"{n_proc} / {n_raw}",
                     "status": "OK" if n_proc == n_raw else "WARN"})
        ids_equal = set(proc[cfg.ID_COL]) == set(raw[cfg.ID_COL])
        rows.append({"version": version, "check": "tập repo_id giống raw", "value": ids_equal,
                     "status": "OK" if ids_equal else "WARN"})
        order_equal = n_proc == n_raw and (proc[cfg.ID_COL].values == raw[cfg.ID_COL].values).all()
        rows.append({"version": version, "check": "thứ tự hàng giống raw", "value": bool(order_equal),
                     "status": "OK" if order_equal else "WARN"})
        dup = int(proc[cfg.ID_COL].duplicated().sum())
        rows.append({"version": version, "check": "repo_id trùng", "value": dup,
                     "status": "WARN" if dup else "OK"})
        missing = proc.isna().sum()
        rows.append({"version": version, "check": "số ô null (tổng)", "value": int(missing.sum()),
                     "status": "OK"})
        bin_cols = [c for c in proc.columns if "bin" in c.lower()]
        rows.append({"version": version, "check": "cột *_bin", "value": ", ".join(bin_cols) or "không",
                     "status": "OK" if bin_cols else "WARN"})

        # Phép chuẩn hóa được tính trên TOÀN BỘ file đầu vào (kể cả hàng trùng ID), nên nếu hai file
        # cùng thứ tự hàng thì đối chiếu theo thứ tự (không bỏ trùng trước). Nếu không, ghép theo repo_id.
        same_rows = n_proc == n_raw and (proc[cfg.ID_COL].values == raw[cfg.ID_COL].values).all()
        if same_rows:
            align = "theo thứ tự hàng (toàn bộ file)"
            x_all, y_all = raw, proc
        else:
            align = "ghép theo repo_id (giữ bản đầu tiên)"
            x_all = raw.drop_duplicates(cfg.ID_COL, keep="first")
            y_all = proc.drop_duplicates(cfg.ID_COL, keep="first")
            x_all = x_all.set_index(cfg.ID_COL)
            y_all = y_all.set_index(cfg.ID_COL)
            common = x_all.index.intersection(y_all.index)
            x_all, y_all = x_all.loc[common], y_all.loc[common]
        for col in [c for c in cfg.RAW_COUNT_COLS if c in proc.columns]:
            x = pd.to_numeric(x_all[col], errors="coerce").to_numpy()
            y = pd.to_numeric(y_all[col], errors="coerce").to_numpy()
            info = infer_transform(x, y)
            transforms.append({"version": version, "column": col, "alignment": align,
                               "inferred_transform": info["method"],
                               "proc_min": float(pd.Series(y).min()), "proc_max": float(pd.Series(y).max()),
                               "raw_min": float(pd.Series(x).min()), "raw_max": float(pd.Series(x).max()),
                               "max_rel_error": str(info["max_rel_error"])})
            log.info("[%s] %s (%s): %s", version, col, align, info["method"])
        for col in bin_cols:
            if "star" in col.lower() or "fork" in col.lower():
                src = cfg.STAR_COL if "star" in col.lower() else cfg.FORK_COL
                merged = raw.drop_duplicates(cfg.ID_COL)[[cfg.ID_COL, src]].merge(
                    proc.drop_duplicates(cfg.ID_COL)[[cfg.ID_COL, col]], on=cfg.ID_COL)
                for lab, grp in merged.groupby(col):
                    bins.append({"version": version, "bin_column": col, "label": lab, "n": len(grp),
                                 "raw_min": grp[src].min(), "raw_median": grp[src].median(),
                                 "raw_max": grp[src].max()})
    save_table(pd.DataFrame(rows), "reconciliation_summary.csv")
    save_table(pd.DataFrame(transforms), "normalization_transform_check.csv")
    if bins:
        save_table(pd.DataFrame(bins), "bin_columns_raw_ranges.csv")
    for r in rows:
        if r.get("status") != "OK":
            log.warning("[%s] %s = %s", r["version"], r["check"], r["value"])


def main() -> None:
    raw = read_raw()
    overview(raw)
    duplicates(raw)
    reconcile(raw)
    log.info("Hoàn tất 01_load_validate")


if __name__ == "__main__":
    main()
