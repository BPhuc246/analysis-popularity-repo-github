"""Tạo dữ liệu TỔNG HỢP để kiểm thử code.

CHÚ Ý: đây KHÔNG phải dữ liệu thật và kết quả chạy trên nó KHÔNG phải kết quả thực nghiệm.
Dùng để kiểm tra pipeline chạy đúng trước khi có dataset thật.

    python tools/synthetic_data.py                 # ghi vào data/raw và data/processed
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ["ml", "api", "web", "cli", "data", "devtools", "security", "game", "ai", "docker"]
NUMERIC_COLS = ["star_count", "forks_count", "open_issues_count", "size_kb"]


def make_synthetic_raw(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    collected = pd.Timestamp("2025-06-01", tz="UTC")
    created = collected - pd.to_timedelta(rng.integers(30, 365 * 10, n), unit="D")
    pushed = created + pd.to_timedelta(rng.integers(0, 3000, n), unit="D")
    pushed = pushed.where(pushed <= collected, collected)

    age_days = (collected - created).days.to_numpy()
    size_kb = np.exp(rng.normal(6, 1.5, n)).round().astype(int)
    desc_len = rng.integers(0, 300, n)
    lang = rng.choice(["Python", "JavaScript", "Go", "Rust", "Java"], n)
    lam = np.exp(0.0008 * age_days + 0.25 * np.log1p(size_kb) - 3 + 0.004 * desc_len + rng.normal(0, 0.8, n))
    stars = rng.poisson(lam * 5)
    forks = rng.binomial(stars, rng.uniform(0.05, 0.4, n))
    open_issues = rng.poisson(np.log1p(size_kb) / 2)
    topics = [str([str(t) for t in rng.choice(TOPICS, int(k), replace=False)])
              for k in rng.integers(0, 4, n)]
    owner = [f"user{i}" for i in rng.integers(0, 60, n)]
    repo_id = np.arange(100000, 100000 + n)
    repo_name = [f"repo_{i}" for i in range(n)]

    return pd.DataFrame({
        "repo_id": repo_id,
        "owner": owner,
        "repo_name": repo_name,
        "full_name": [f"{o}/{r}" for o, r in zip(owner, repo_name)],
        "primary_language": lang,
        "languages": [f"{{'{l}': {s * 1000}}}" for l, s in zip(lang, size_kb)],
        "description": [" ".join(["word"] * (int(d) // 5)) for d in desc_len],
        "read_me": ["# README\n\nSome text."] * n,
        "topics": topics,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at": pushed.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pushed_at": pushed.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collected_at": [collected.strftime("%Y-%m-%dT%H:%M:%SZ")] * n,
        "open_issues_count": open_issues,
        "size_kb": size_kb,
        "has_issues": rng.random(n) < 0.9,
        "has_wiki": rng.random(n) < 0.3,
        "license_key": rng.choice(["mit", "apache-2.0", "gpl-3.0", ""], n),
        "default_branch": rng.choice(["main", "master"], n),
        "star_count": stars,
        "forks_count": forks,
    })


def make_processed(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    """method: minmax | zscore | scale (MaxAbs). Thêm cột bin để kiểm tra cơ chế loại leakage."""
    out = raw.copy()
    for c in NUMERIC_COLS:
        x = out[c].astype(float)
        if method == "minmax":
            out[c] = (x - x.min()) / (x.max() - x.min())
        elif method == "zscore":
            out[c] = (x - x.mean()) / x.std()
        elif method == "scale":
            out[c] = x / x.abs().max()
        else:
            raise ValueError(method)
    out["star_bin"] = pd.qcut(raw["star_count"], 5, labels=False, duplicates="drop").astype(str)
    out["forks_bin"] = pd.qcut(raw["forks_count"], 5, labels=False, duplicates="drop").astype(str)
    return out


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed" / "chuyen_doi_pha_loai"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    raw = make_synthetic_raw()
    raw.to_csv(raw_dir / "github_repos_chua_chuan_hoa_raw.csv", index=False)
    names = {"minmax": "minmax_github_repos_binned.csv", "scale": "scale_github_repos_binned.csv",
             "zscore": "zscore_github_repos_binned.csv"}
    for method, fname in names.items():
        make_processed(raw, method).to_csv(proc_dir / fname, index=False)
    print("Đã tạo dữ liệu TỔNG HỢP (chỉ để kiểm thử) tại", ROOT / "data")


if __name__ == "__main__":
    sys.exit(main())
