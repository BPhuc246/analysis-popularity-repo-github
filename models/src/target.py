"""Biến mục tiêu: PopularityScore = (StarPercentile + ForkPercentile) / 2 (mục 3.1 kế hoạch).

- Tính từ star_count và forks_count GỐC trong dataset raw, không từ bản đã scale.
- Percentile là phân vị tương đối trong dataset; mỗi thành phần đóng góp 50%.
- Đây là định nghĩa target, không phải feature. Không được đưa star/fork vào X.
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def build_popularity_score(raw: pd.DataFrame) -> pd.DataFrame:
    if not raw[C.ID_COL].is_unique:
        raise ValueError("repo_id trong dataset raw không duy nhất; không thể join target an toàn.")
    stars = pd.to_numeric(raw[C.STAR_COL], errors="coerce")
    forks = pd.to_numeric(raw[C.FORK_COL], errors="coerce")
    star_pct = stars.rank(pct=True, method="average")   # NaN được giữ nguyên
    fork_pct = forks.rank(pct=True, method="average")
    score = (star_pct + fork_pct) / 2
    return pd.DataFrame({C.ID_COL: raw[C.ID_COL].to_numpy(), C.TARGET_COL: score.to_numpy()})
