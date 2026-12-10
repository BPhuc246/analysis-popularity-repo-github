"""Bổ sung cột GitHub (GraphQL) vào raw -> raw v2. Thiết kế chịu lỗi và nhanh:

Tốc độ:
  - Gộp GRAPHQL_BATCH_SIZE repo vào một request (alias r0..rN), đếm bằng totalCount.
  - Chạy song song GRAPHQL_WORKERS batch; rate limit dùng chung qua một khóa.
  - Checkpoint dạng append sau mỗi batch; chạy lại sẽ bỏ qua repo đã xong.

Chịu lỗi:
  - Repo NOT_FOUND (alias trả lỗi NOT_FOUND) được đánh dấu status=not_found và BỎ QUA vĩnh viễn.
  - Nếu cả batch lỗi (timeout, 5xx, lỗi truy vấn), batch được CHIA ĐÔI đệ quy để cô lập đúng
    repo gây lỗi; repo lỗi đơn lẻ được đánh dấu status=error và sẽ thử lại ở lần chạy sau.
  - Không có lỗi nào làm dừng toàn bộ tiến trình; cuối cùng in thống kê ok/not_found/error.

Ánh xạ trường:
  subscribers_count <- watchers.totalCount
  closed/total issues <- issues(states: CLOSED) / issues (không tính PR)
  open/merged PR <- pullRequests(states: OPEN / MERGED)
  closed_pull_requests_count <- CLOSED + MERGED (khớp REST state=closed)
  commits_last_30/90_days, total_commits_count, last_commit_date <- defaultBranchRef.history
  total_releases_count <- releases.totalCount
  total_contributors_count <- REST /contributors (tùy chọn, --with-contributors)

Chạy:
  export GITHUB_TOKEN=...
  python preprocessing/enrich_github.py --dry-run
  python preprocessing/enrich_github.py --limit 50
  python preprocessing/enrich_github.py
"""
import argparse
import csv
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from .config import (CHECKPOINT_PATH, ERROR, GRAPHQL_BATCH_SIZE, GRAPHQL_MIN_REMAINING,
                    GRAPHQL_WORKERS, NEW_GITHUB_COLS, NOT_FOUND, OK, RAW_PATH, RAW_V2_PATH)

GRAPHQL_URL = "https://api.github.com/graphql"
REST_URL = "https://api.github.com"
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
STATUS_COL = "enrichment_status"
ERROR_COL = "enrichment_error"
TIME_COL = "enrichment_collected_at"
CHECKPOINT_FIELDS = ["repo_id", STATUS_COL, ERROR_COL, TIME_COL, "last_commit_date"] + NEW_GITHUB_COLS

REPO_FIELDS = """
  watchers { totalCount }
  issuesAll: issues { totalCount }
  issuesClosed: issues(states: CLOSED) { totalCount }
  prOpen: pullRequests(states: OPEN) { totalCount }
  prClosed: pullRequests(states: CLOSED) { totalCount }
  prMerged: pullRequests(states: MERGED) { totalCount }
  releases { totalCount }
  defaultBranchRef {
    target {
      ... on Commit {
        history { totalCount }
        lastCommit: history(first: 1) { nodes { committedDate } }
        c30: history(since: $since30, until: $until) { totalCount }
        c90: history(since: $since90, until: $until) { totalCount }
      }
    }
  }
"""


def build_query(pairs):
    lines = [f'r{i}: repository(owner: "{o}", name: "{n}") {{ {REPO_FIELDS} }}'
             for i, (o, n) in enumerate(pairs)]
    return ("query($since30: GitTimestamp!, $since90: GitTimestamp!, $until: GitTimestamp!) {\n"
            + "\n".join(lines) + "\n rateLimit { remaining resetAt cost }\n}")


def _tc(node):
    return None if node is None else int(node.get("totalCount", 0))


def parse_repo(node):
    target = (node.get("defaultBranchRef") or {}).get("target") or {}
    last_nodes = (target.get("lastCommit") or {}).get("nodes") or []
    closed_pr, merged_pr = _tc(node.get("prClosed")), _tc(node.get("prMerged"))
    return {
        "subscribers_count": _tc(node.get("watchers")),
        "closed_issues_count": _tc(node.get("issuesClosed")),
        "total_issues_count": _tc(node.get("issuesAll")),
        "open_pull_requests_count": _tc(node.get("prOpen")),
        "closed_pull_requests_count": None if closed_pr is None or merged_pr is None else closed_pr + merged_pr,
        "merged_pull_requests_count": merged_pr,
        "commits_last_30_days": _tc(target.get("c30")),
        "commits_last_90_days": _tc(target.get("c90")),
        "total_commits_count": _tc(target.get("history")),
        "total_releases_count": _tc(node.get("releases")),
        "last_commit_date": last_nodes[0]["committedDate"] if last_nodes else None,
    }


class GitHubClient:
    """Dùng chung giữa các luồng. Khi rate limit thấp, mọi luồng cùng chờ đến lúc reset."""

    def __init__(self, token):
        self.token = token
        self._lock = threading.Lock()
        self._pause_until = 0.0
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ie313-github-enrichment",
        })

    def _respect_pause(self):
        while True:
            with self._lock:
                wait = self._pause_until - time.time()
            if wait <= 0:
                return
            time.sleep(min(wait, 30))

    def _set_pause(self, seconds):
        with self._lock:
            self._pause_until = max(self._pause_until, time.time() + seconds)

    @staticmethod
    def _backoff(resp, attempt):
        retry_after = int(resp.headers.get("Retry-After", 0) or 0)
        reset = resp.headers.get("X-RateLimit-Reset")
        if retry_after:
            return retry_after + 1
        if resp.headers.get("X-RateLimit-Remaining") == "0" and reset:
            return max(1, int(reset) - int(time.time()) + 1)
        return min(2 ** attempt, 60)

    def graphql(self, query, variables, retries=4):
        """Trả về payload. Ném RuntimeError nếu lỗi tạm thời vẫn còn sau các lần thử."""
        last = "không rõ"
        for attempt in range(retries):
            self._respect_pause()
            try:
                r = self.session.post(GRAPHQL_URL, json={"query": query, "variables": variables}, timeout=90)
            except requests.RequestException as e:
                last = f"network: {type(e).__name__}"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code in (403, 429, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                wait = self._backoff(r, attempt)
                if r.status_code in (403, 429):
                    self._set_pause(wait)
                time.sleep(wait)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            payload = r.json()
            errors = payload.get("errors") or []
            if payload.get("data") is None and any(e.get("type") == "RATE_LIMITED" for e in errors):
                last = "RATE_LIMITED"
                self._set_pause(60 * (attempt + 1))
                continue
            return payload
        raise RuntimeError(f"GraphQL lỗi tạm thời ({last})")

    def contributors_count(self, owner, name):
        for attempt in range(4):
            self._respect_pause()
            r = self.session.get(f"{REST_URL}/repos/{owner}/{name}/contributors", params={"per_page": 1}, timeout=30)
            if r.status_code in (403, 429, 502, 503, 504):
                time.sleep(self._backoff(r, attempt))
                continue
            break
        if r.status_code == 404:
            return None
        if r.status_code == 204 or not r.content:
            return 0
        m = re.search(r'[?&]page=(\d+)>; rel="last"', r.headers.get("Link", ""))
        return int(m.group(1)) if m else len(r.json())


def query_items(client, items, snapshot):
    """Một request GraphQL cho các item [(repo_id, owner, name)].
    Trả về (nodes_by_index, errors_by_index). Ném lỗi nếu cả request thất bại."""
    variables = {
        "since30": (snapshot - pd.Timedelta(days=30)).isoformat(),
        "since90": (snapshot - pd.Timedelta(days=90)).isoformat(),
        "until": snapshot.isoformat(),
    }
    payload = client.graphql(build_query([(o, n) for _, o, n in items]), variables)
    data = payload.get("data")
    if data is None:
        msgs = "; ".join(str(e.get("type") or e.get("message")) for e in payload.get("errors") or [])
        raise RuntimeError(f"truy vấn thất bại: {msgs[:200]}")
    errors = {}
    for e in payload.get("errors") or []:
        path = e.get("path") or []
        if path and str(path[0]).startswith("r"):
            idx = int(str(path[0])[1:])
            errors.setdefault(idx, f"{e.get('type') or ''} {e.get('message', '')}".strip())
    nodes = {i: data.get(f"r{i}") for i in range(len(items))}
    return nodes, errors


def resolve_batch(client, items, snapshot, with_contributors, depth=0):
    """Thử cả batch; nếu lỗi thì chia đôi đệ quy để cô lập repo gây lỗi."""
    try:
        nodes, errors = query_items(client, items, snapshot)
    except RuntimeError as e:
        if len(items) > 1:
            mid = len(items) // 2
            return (resolve_batch(client, items[:mid], snapshot, with_contributors, depth + 1)
                    + resolve_batch(client, items[mid:], snapshot, with_contributors, depth + 1))
        repo_id = items[0][0]
        return [{"repo_id": repo_id, STATUS_COL: ERROR, ERROR_COL: str(e)[:200], TIME_COL: snapshot.isoformat()}]

    records = []
    for i, (repo_id, owner, name) in enumerate(items):
        base = {"repo_id": repo_id, TIME_COL: snapshot.isoformat()}
        node = nodes.get(i)
        if node is None:
            err = errors.get(i, "")
            if "NOT_FOUND" in err or "Could not resolve" in err or not err:
                records.append({**base, STATUS_COL: NOT_FOUND, ERROR_COL: err[:200]})
            else:
                records.append({**base, STATUS_COL: ERROR, ERROR_COL: err[:200]})
            continue
        vals = parse_repo(node)
        status, err = OK, ""
        if with_contributors:
            try:
                vals["total_contributors_count"] = client.contributors_count(owner, name)
            except Exception as e:
                status, err = ERROR, f"contributors: {type(e).__name__}"
        records.append({**base, **vals, STATUS_COL: status, ERROR_COL: err})
    return records


def run_batch(client, items, with_contributors):
    snapshot = pd.Timestamp.now(tz="UTC")
    try:
        return resolve_batch(client, items, snapshot, with_contributors)
    except Exception as e:  # không để một batch làm dừng tiến trình
        return [{"repo_id": rid, STATUS_COL: ERROR, ERROR_COL: f"unexpected: {type(e).__name__}",
                 TIME_COL: snapshot.isoformat()} for rid, _, _ in items]


def validate_raw(df):
    assert df["repo_id"].notna().all(), "repo_id có giá trị null"
    assert df["repo_id"].is_unique, "repo_id bị trùng"
    assert df["full_name"].notna().all(), "full_name có giá trị null"
    assert df["full_name"].str.contains("/", regex=False).all(), "full_name phải có dạng owner/repo"


def load_checkpoint(path):
    if not path.exists():
        return {}, set()
    prev = pd.read_csv(path).drop_duplicates(subset="repo_id", keep="last")
    # Checkpoint cũ có header khác: chuyển sang header hiện tại TRƯỚC khi ghi thêm,
    # nếu không các dòng mới sẽ có số cột khác header và làm hỏng file.
    if list(pd.read_csv(path, nrows=0).columns) != CHECKPOINT_FIELDS:
        prev.reindex(columns=CHECKPOINT_FIELDS).to_csv(path, index=False)
        print("[resume] đã chuyển checkpoint sang header mới")
    records = {int(r["repo_id"]): r for r in prev.to_dict("records")}
    # Checkpoint cũ thiếu last_commit_date (lỗi bản trước): các repo ok phải lấy lại
    if "last_commit_date" not in prev.columns:
        print("[resume] checkpoint cũ thiếu last_commit_date -> sẽ lấy lại các repo ok")
        finished = {rid for rid, r in records.items() if r.get(STATUS_COL) == NOT_FOUND}
    else:
        finished = {rid for rid, r in records.items() if r.get(STATUS_COL) in (OK, NOT_FOUND)}
    return records, finished


def append_checkpoint(path, records):
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for rec in records:
            w.writerow({k: rec.get(k) for k in CHECKPOINT_FIELDS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=RAW_V2_PATH)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--batch-size", type=int, default=GRAPHQL_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=GRAPHQL_WORKERS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--with-contributors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    validate_raw(df)
    print(f"[input] {args.input.name}: {len(df)} repo, schema hợp lệ")
    if args.dry_run:
        return

    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise SystemExit("Chưa cấu hình GITHUB_TOKEN")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    _, finished = load_checkpoint(args.checkpoint)
    print(f"[resume] đã xong: {len(finished)} repo (ok + not_found); sẽ thử lại lỗi trước đó")

    todo = df[~df["repo_id"].isin(finished)]
    if args.limit:
        todo = todo.head(args.limit)

    items, skipped_invalid = [], []
    for row in todo.itertuples(index=False):
        owner, name = row.full_name.split("/", 1)
        if NAME_RE.match(owner) and NAME_RE.match(name):
            items.append((int(row.repo_id), owner, name))
        else:
            skipped_invalid.append({"repo_id": row.repo_id, STATUS_COL: NOT_FOUND,
                                    ERROR_COL: "invalid_name", TIME_COL: pd.Timestamp.now(tz="UTC").isoformat()})
    if skipped_invalid:
        append_checkpoint(args.checkpoint, skipped_invalid)

    client = GitHubClient(token)
    batches = [items[i:i + args.batch_size] for i in range(0, len(items), args.batch_size)]
    start, finished_n = time.time(), 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_batch, client, b, args.with_contributors): b for b in batches}
        for fut in as_completed(futures):
            records = fut.result()
            append_checkpoint(args.checkpoint, records)
            finished_n += len(futures[fut])
            rate = finished_n / max(time.time() - start, 1e-6)
            print(f"[progress] {finished_n}/{len(items)} | {rate:.1f} repo/s", flush=True)

    final = pd.read_csv(args.checkpoint).drop_duplicates(subset="repo_id", keep="last")
    base = df.drop(columns=[c for c in NEW_GITHUB_COLS + ["last_commit_date", STATUS_COL, ERROR_COL, TIME_COL]
                            if c in df.columns])
    result = base.merge(final, on="repo_id", how="left", validate="one_to_one")
    result[STATUS_COL] = result[STATUS_COL].fillna("pending")
    result.to_csv(args.output, index=False)
    counts = result[STATUS_COL].value_counts().to_dict()
    print(f"[done] {args.output.name}: {result.shape} | trạng thái: {counts} | {time.time() - start:.0f}s")
    if counts.get(ERROR, 0):
        print(f"[note] còn {counts[ERROR]} repo lỗi tạm thời; chạy lại script để thử lại")


if __name__ == "__main__":
    main()
