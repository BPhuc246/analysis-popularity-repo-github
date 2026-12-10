"""CHỈ DÙNG KIỂM TRA CHẠY CODE. Dữ liệu giả cùng schema raw v2 (kèm enrichment_status).
Không dùng để báo cáo kết quả."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import NEW_GITHUB_COLS, RAW_DIR

out = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_DIR / "synthetic_raw_v2.csv"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
rng = np.random.default_rng(0)
now = pd.Timestamp("2026-10-26T02:00:00Z")
fmt = "%Y-%m-%dT%H:%M:%SZ"
langs = ["Python", "TypeScript", "Go", "Rust", "JavaScript", "C++", "Java"]
topic_pool = [f"t{i}" for i in range(40)]
rows = []
for i in range(n):
    age = int(rng.integers(30, 1100)); push = int(rng.integers(0, 400))
    topics = list(rng.choice(topic_pool, size=int(rng.integers(0, 8)), replace=False))
    issues = int(rng.poisson(20)); commits90 = int(rng.poisson(40)); contrib = int(rng.poisson(15))
    score = 0.001 * age - 0.002 * push + 0.2 * np.log1p(commits90) + 0.3 * np.log1p(contrib) + 0.1 * np.log1p(len(topics))
    stars = int(np.exp(rng.normal(5, 1.5) + score)); forks = int(stars * rng.uniform(0.05, 0.3))
    closed_i = int(issues * rng.uniform(0.3, 0.9)); total_i = issues + closed_i
    merged = int(rng.poisson(10)); closed_pr = merged + int(rng.poisson(3))
    status = "not_found" if rng.random() < 0.03 else ("error" if rng.random() < 0.01 else "ok")
    rows.append({
        "repo_id": 200000 + i, "owner": f"o{i % 200}", "repo_name": f"r{i}", "full_name": f"o{i % 200}/r{i}",
        "primary_language": str(rng.choice(langs)),
        "languages": json.dumps(list(rng.choice(langs, size=int(rng.integers(1, 4)), replace=False))),
        "description": None if rng.random() < 0.1 else f"Project {i} description text",
        "read_me": "TRUE" if rng.random() < 0.9 else "FALSE",
        "topics": json.dumps(topics),
        "license_key": str(rng.choice(["mit", "apache-2.0", "other", "none"])),
        "created_at": (now - pd.Timedelta(days=age)).strftime(fmt),
        "updated_at": now.strftime(fmt),
        "pushed_at": (now - pd.Timedelta(days=push)).strftime(fmt),
        "collected_at": now.strftime(fmt),
        "star_count": stars, "forks_count": forks, "open_issues_count": issues,
        "size_kb": int(rng.lognormal(9, 1.2)),
        "has_issues": "TRUE", "has_wiki": "TRUE" if rng.random() < 0.7 else "FALSE",
        "default_branch": "main",
        "subscribers_count": int(rng.poisson(30)) if rng.random() > 0.05 else None,
        "closed_issues_count": closed_i, "total_issues_count": total_i,
        "open_pull_requests_count": int(rng.poisson(3)), "closed_pull_requests_count": closed_pr,
        "merged_pull_requests_count": merged, "commits_last_30_days": int(commits90 / 3),
        "commits_last_90_days": commits90, "total_commits_count": int(rng.integers(50, 5000)),
        "total_contributors_count": contrib, "total_releases_count": int(rng.poisson(5)),
        "last_commit_date": (now - pd.Timedelta(days=push)).strftime(fmt),
        "enrichment_collected_at": now.strftime(fmt), "enrichment_error": "",
        "enrichment_status": status,
    })
pd.DataFrame(rows).to_csv(out, index=False)
print(f"wrote {n} rows -> {out}")
