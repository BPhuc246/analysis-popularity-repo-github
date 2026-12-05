import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.features import assert_no_leakage, build_features, parse_list


def _row(**kw):
    base = {
        "repo_id": "1", "owner": "o", "repo_name": "r", "full_name": "o/r",
        "primary_language": "Python", "languages": "{'Python': 100}", "description": "hello",
        "read_me": "# x", "topics": "['ml', 'api']", "created_at": "2020-01-01T00:00:00Z",
        "updated_at": "2020-06-01T00:00:00Z", "pushed_at": "2020-05-01T00:00:00Z",
        "collected_at": "2020-01-11T00:00:00Z", "open_issues_count": 3, "size_kb": 500,
        "has_issues": True, "has_wiki": False, "license_key": "mit", "default_branch": "main",
        "star_count": 42, "forks_count": 7,
    }
    base.update(kw)
    return pd.DataFrame([base])


@pytest.mark.parametrize("value, expected", [
    ("['ml', 'api']", ["ml", "api"]),
    ("{'Python': 1, 'Go': 2}", ["Python", "Go"]),
    ("Python, Go", ["Python", "Go"]),
    ("", []),
    (None, []),
    (float("nan"), []),
    (["a"], ["a"]),
])
def test_parse_list(value, expected):
    assert parse_list(value) == expected


def test_repo_age_days_uses_collected_at():
    X = build_features(_row())
    assert X["repo_age_days"].iloc[0] == pytest.approx(10.0)


def test_no_leakage_columns_in_features():
    X = build_features(_row())
    assert "star_count" not in X.columns and "forks_count" not in X.columns
    assert not any(C.is_binned_column(c) for c in X.columns)
    assert not any(c in C.ID_COLS for c in X.columns)


def test_binned_and_target_columns_never_enter_X():
    X = build_features(_row(star_bin="3", forks_bin="1"))
    assert "star_bin" not in X.columns and "forks_bin" not in X.columns


def test_assert_no_leakage_raises():
    X = pd.DataFrame({"repo_age_days": [1.0], "star_count": [5]})
    with pytest.raises(ValueError):
        assert_no_leakage(X)


def test_signed_log_is_finite_for_negative_values():
    X = build_features(_row(size_kb=-2.0))
    assert np.isfinite(X["log_size_kb"].iloc[0])


def test_missing_optional_fields_do_not_crash():
    X = build_features(pd.DataFrame([{"description": None}]))
    assert len(X) == 1 and not X.isna().all(axis=None)
