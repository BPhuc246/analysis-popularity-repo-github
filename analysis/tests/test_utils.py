import numpy as np
import pandas as pd
import pytest

from utils.parsing import clean_text, parse_bool, parse_list
from utils.plotting import safe_log1p, top_levels
from utils.stats_tests import eta_squared, games_howell, holm, iqr_bounds, infer_transform, welch_anova


@pytest.mark.parametrize("value, expected", [
    ("['ml', 'api']", ["ml", "api"]),
    ('["ml", "api"]', ["ml", "api"]),
    ("{'Python': 1, 'Go': 2}", ["Python", "Go"]),
    ("Python, Go", ["Python", "Go"]),
    ("", []),
    (None, []),
])
def test_parse_list_ok(value, expected):
    parsed, ok = parse_list(value)
    assert ok and parsed == expected


def test_parse_list_malformed_not_counted():
    parsed, ok = parse_list("[{'Python': 1")
    assert ok is False and parsed == []


@pytest.mark.parametrize("value, expected, valid", [
    (True, True, True), ("TRUE", True, True), ("0", False, True), (np.nan, None, True), ("maybe", None, False),
])
def test_parse_bool(value, expected, valid):
    v, ok = parse_bool(value)
    assert ok is valid and v == expected


def test_clean_text_trims_and_labels_missing():
    assert clean_text("  Python   ") == "Python"
    assert clean_text(np.nan) == "(thiếu)"


def test_safe_log1p_keeps_negative_as_nan():
    out = safe_log1p(pd.Series([-1.0, 0.0, 9.0]))
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 0.0 and out.iloc[2] == pytest.approx(np.log(10))


def test_top_levels_respects_min_and_exclusion():
    s = pd.Series(["a"] * 40 + ["b"] * 35 + ["c"] * 5 + ["Khác (nhóm hiếm)"] * 50)
    assert top_levels(s, 5, 30, exclude=["Khác (nhóm hiếm)"]) == ["a", "b"]


def test_holm_monotone_and_handles_nan():
    p = np.array([0.01, 0.04, np.nan, 0.03])
    adj = holm(p)
    assert np.isnan(adj[2]) and np.all(adj[[0, 1, 3]] <= 1)
    assert adj[0] == pytest.approx(0.03)


def test_welch_anova_detects_and_not():
    rng = np.random.default_rng(0)
    g = [rng.normal(0, 1, 200), rng.normal(0.8, 2, 200), rng.normal(-0.5, 1, 200)]
    F, df1, _, p = welch_anova(g)
    assert F > 10 and p < 1e-6 and df1 == 2
    g2 = [rng.normal(0, 1, 300) for _ in range(3)]
    assert welch_anova(g2)[3] > 0.01


def test_eta_squared_in_unit_interval():
    eta = eta_squared([np.array([1.0, 2, 3]), np.array([10.0, 11, 12])])
    assert 0 < eta < 1


def test_games_howell_separates_pair():
    rng = np.random.default_rng(2)
    g = [rng.normal(0, 1, 150), rng.normal(0, 1, 150), rng.normal(3, 1, 150)]
    res = games_howell(g, ["a", "b", "c"])
    assert len(res) == 3
    assert res[(res.group_1 == "a") & (res.group_2 == "c")]["p_adj_holm"].iloc[0] < 0.001
    assert res[(res.group_1 == "a") & (res.group_2 == "b")]["p_adj_holm"].iloc[0] > 0.05


def test_iqr_bounds_flags_extreme():
    lo, hi = iqr_bounds(pd.Series([1, 2, 3, 4, 5, 100]))
    assert hi < 100 and lo < 1


def test_infer_transform_detects_versions():
    x = np.array([10.0, 20.0, 50.0, 100.0])
    assert infer_transform(x, (x - x.min()) / (x.max() - x.min()))["method"] == "minmax"
    z = np.random.default_rng(3).normal(50, 10, 400)
    assert infer_transform(z, (z - z.mean()) / z.std())["method"].startswith("zscore")
    xa = np.array([-4.0, 2.0, 8.0, 1.0, 5.0])
    assert infer_transform(xa, xa / np.abs(xa).max())["method"] == "maxabs"


def test_infer_transform_reports_ambiguity_and_nonaffine():
    x = np.array([0.0, 1.0, 5.0, 10.0])
    assert "hoặc" in infer_transform(x, x / x.max())["method"]
    y = np.log1p(np.linspace(1, 100, 200))
    assert "không khớp" in infer_transform(np.linspace(1, 100, 200), y)["method"]
