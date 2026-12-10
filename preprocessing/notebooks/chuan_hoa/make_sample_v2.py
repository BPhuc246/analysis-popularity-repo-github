"""Tạo raw v2 MẪU từ 4 dòng raw gốc: giữ cột cũ, thêm cột mới để trống, status = pending."""
import sys
from pathlib import Path

import pandas as pd

from .config import NEW_GITHUB_COLS, SAMPLE_RAW_PATH, SAMPLE_V2_PATH

src = SAMPLE_RAW_PATH
dst = SAMPLE_V2_PATH
df = pd.read_csv(src)
for c in NEW_GITHUB_COLS + ["last_commit_date", "enrichment_collected_at", "enrichment_error"]:
    df[c] = pd.NA
df["enrichment_status"] = "pending"
df.to_csv(dst, index=False)
print(f"wrote {dst.name}: {df.shape}")
