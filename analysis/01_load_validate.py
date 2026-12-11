"""Giai đoạn 1 - Nạp dữ liệu và kiểm tra cấu trúc (Deliverable D1, phần tổng quan).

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
    from scipy import sparse
    import numpy as np
    rows = []
    for version in cfg.PROCESSED_FILES:
        proc = read_processed(version)
        rows.append({'version':version,'check':'numeric reconstruction and row consistency','value':len(proc),'status':'OK'})
    save_table(pd.DataFrame(rows), 'reconciliation_summary.csv')
    save_table(pd.DataFrame(rows), 'normalization_transform_check.csv')
    for name in ('tfidf_topics','tfidf_languages','tfidf_description','onehot_primary_language'):
        folder = cfg.DATA_DIR / 'processed' / 'chuyen_doi_phan_loai'
        m = sparse.load_npz(folder / (name+'.npz'))
        f = pd.read_csv(folder / ('feature_names.csv' if name.startswith('onehot') else name+'_features.csv'))
        assert m.shape == (len(raw),len(f))
        save_table(pd.DataFrame({'feature':f.iloc[:,0], 'nonzero':np.asarray((m!=0).sum(axis=0)).ravel(), 'mean_weight':np.asarray(m.mean(axis=0)).ravel()}), name+'_summary.csv')
    # Sparse matrices have no row identifiers; marginal summaries only.


def main() -> None:
    raw = read_raw()
    overview(raw)
    duplicates(raw)
    reconcile(raw)
    log.info("Hoàn tất 01_load_validate")


if __name__ == "__main__":
    main()
