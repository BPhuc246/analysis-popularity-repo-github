"""Tạo dữ liệu TỔNG HỢP để kiểm thử pipeline. KHÔNG phải dữ liệu thật.

Cố ý chèn lỗi thật để kiểm tra bước làm sạch: repo_id trùng, số âm, ngày sai định dạng,
list hỏng, phân loại viết hoa/thường và thừa khoảng trắng, boolean không chuẩn.

    python tests/make_synthetic.py      (ghi vào analysis/data/ — chỉ dùng để thử nghiệm)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
TOPICS = ["ml", "api", "web", "cli", "data", "devtools", "security", "game", "ai", "docker"]
LANGS = ["Python", "JavaScript", "Go", "Rust", "Java", "TypeScript", "C++", "Shell", "Ruby", "Kotlin"]
LICENSES = ["mit", "apache-2.0", "gpl-3.0", "bsd-3-clause", ""]
NUMERIC_COLS = ["star_count", "forks_count", "open_issues_count", "size_kb"]


def make_raw(n: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    collected = pd.Timestamp("2025-06-01", tz="UTC")
    created = collected - pd.to_timedelta(rng.integers(30, 365 * 12, n), unit="D")
    pushed = created + pd.to_timedelta(rng.integers(0, 3000, n), unit="D")
    pushed = pushed.where(pushed <= collected, collected)
    age = (collected - created).days.to_numpy()
    size = np.exp(rng.normal(6, 1.5, n)).round().astype(int)
    desc = rng.integers(0, 300, n)
    lang_idx = rng.integers(0, len(LANGS), n)
    lang = np.array(LANGS)[lang_idx]
    lam = np.exp(0.0006 * age + 0.25 * np.log1p(size) - 3 + 0.004 * desc
                 + 0.4 * (lang_idx == 0) + rng.normal(0, 0.9, n))
    stars = rng.poisson(lam * 4)
    forks = rng.binomial(stars, rng.uniform(0.05, 0.4, n))
    issues = rng.poisson(np.log1p(size) / 2)
    topics = [str([str(t) for t in rng.choice(TOPICS, int(k), replace=False)]) for k in rng.integers(0, 4, n)]
    owner = [f"user{i}" for i in rng.integers(0, 90, n)]
    names = [f"repo_{i}" for i in range(n)]
    lang_str = np.array(lang, dtype=object)
    # lỗi có chủ đích: viết hoa/thường, khoảng trắng
    mask_case = rng.random(n) < 0.03
    lang_str[mask_case] = [s.lower() for s in lang_str[mask_case]]
    mask_space = rng.random(n) < 0.02
    lang_str[mask_space] = [f"  {s} " for s in lang_str[mask_space]]
    df = pd.DataFrame({
        "repo_id": np.arange(100000, 100000 + n),
        "owner": owner,
        "repo_name": names,
        "full_name": [f"{o}/{r}" for o, r in zip(owner, names)],
        "primary_language": lang_str,
        "languages": [f"{{'{l.strip()}': {s * 1000}}}" for l, s in zip(lang, size)],
        "description": [" ".join(["word"] * (int(d) // 5)) for d in desc],
        "read_me": np.where(rng.random(n) < 0.8, "# README\n\nText.", ""),
        "topics": topics,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at": pushed.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pushed_at": pushed.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collected_at": [collected.strftime("%Y-%m-%dT%H:%M:%SZ")] * n,
        "open_issues_count": issues,
        "size_kb": size,
        "has_issues": rng.random(n) < 0.9,
        "has_wiki": rng.random(n) < 0.3,
        "license_key": rng.choice(LICENSES, n, p=[0.4, 0.25, 0.15, 0.1, 0.1]),
        "default_branch": rng.choice(["main", "master"], n),
        "star_count": stars,
        "forks_count": forks,
    })
    # lỗi có chủ đích
    df.loc[5, "repo_id"] = df.loc[4, "repo_id"]                # repo_id trùng
    df.loc[10, "size_kb"] = -3                                  # số âm
    df.loc[20, "created_at"] = "2025/13/45"                     # ngày sai định dạng
    df.loc[30, "languages"] = "[{'Python': 1"                   # list hỏng
    df["has_wiki"] = df["has_wiki"].astype(object)
    df.loc[40, "has_wiki"] = "maybe"                            # boolean không chuẩn
    df.loc[50, "pushed_at"] = "2030-01-01T00:00:00Z"            # pushed sau collected
    return df


def make_processed(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    out = raw.copy()
    for c in NUMERIC_COLS:
        x = pd.to_numeric(out[c], errors="coerce").astype(float)
        if method == "minmax":
            out[c] = (x - x.min()) / (x.max() - x.min())
        elif method == "zscore":
            out[c] = (x - x.mean()) / x.std()
        else:
            out[c] = x / x.abs().max()
    out["star_bin"] = pd.qcut(pd.to_numeric(raw["star_count"], errors="coerce"), 5,
                              labels=False, duplicates="drop").astype(str)
    out["fork_bin"] = pd.qcut(pd.to_numeric(raw["forks_count"], errors="coerce"), 5,
                              labels=False, duplicates="drop").astype(str)
    return out


def main() -> None:
    raw_dir = ANALYSIS / "data" / "raw"
    proc_dir = ANALYSIS / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    raw = make_raw()
    raw.to_csv(raw_dir / "github_repos_chua_chuan_hoa_raw.csv", index=False)
    for m, f in {"minmax": "minmax_github_repos_binned.csv", "scale": "scale_github_repos_binned.csv",
                 "zscore": "zscore_github_repos_binned.csv"}.items():
        make_processed(raw, m).to_csv(proc_dir / f, index=False)
    print("Đã ghi dữ liệu TỔNG HỢP vào", ANALYSIS / "data", "(chỉ để thử nghiệm)")


if __name__ == "__main__":
    sys.exit(main())
