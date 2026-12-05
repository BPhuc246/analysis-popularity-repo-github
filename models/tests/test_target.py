import numpy as np
import pandas as pd
import pytest

from src.target import build_popularity_score


def _raw(stars, forks):
    return pd.DataFrame({"repo_id": range(len(stars)), "star_count": stars, "forks_count": forks})


def test_score_in_unit_interval_and_monotonic():
    s = build_popularity_score(_raw([1, 5, 10, 100], [0, 2, 3, 50]))["popularity_score"]
    assert ((s > 0) & (s <= 1)).all()
    assert s.is_monotonic_increasing


def test_equal_weight_of_star_and_fork_percentile():
    # star pct = [1/3, 2/3, 1]; fork pct = [1, 2/3, 1/3]; trung bình luôn = 2/3
    s = build_popularity_score(_raw([1, 2, 3], [3, 2, 1]))["popularity_score"].to_numpy()
    assert np.allclose(s, 2 / 3)


def test_missing_counts_propagate_as_nan():
    s = build_popularity_score(_raw([1, np.nan, 3], [1, 2, 3]))["popularity_score"]
    assert np.isnan(s.iloc[1])


def test_duplicate_repo_id_raises():
    raw = pd.DataFrame({"repo_id": [1, 1], "star_count": [1, 2], "forks_count": [1, 2]})
    with pytest.raises(ValueError):
        build_popularity_score(raw)
