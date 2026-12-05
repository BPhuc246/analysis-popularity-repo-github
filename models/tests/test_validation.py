import numpy as np

from src.data_validation import infer_transform


def test_detects_minmax():
    x = np.array([10.0, 20.0, 50.0, 100.0])
    y = (x - x.min()) / (x.max() - x.min())
    assert infer_transform(x, y)["method"] == "minmax"


def test_detects_zscore():
    x = np.random.default_rng(0).normal(50, 10, 500)
    y = (x - x.mean()) / x.std()
    assert infer_transform(x, y)["method"].startswith("zscore")


def test_detects_maxabs():
    x = np.array([-4.0, 2.0, 8.0, 1.0, 5.0])
    y = x / np.abs(x).max()
    assert infer_transform(x, y)["method"] == "maxabs"


def test_reports_unknown_transform_honestly():
    x = np.linspace(1, 100, 200)
    y = np.log1p(x)  # không phải affine
    assert "không khớp" in infer_transform(x, y)["method"]


def test_reports_ambiguity_when_minmax_equals_maxabs():
    # min = 0 nên MinMax và MaxAbs cho cùng kết quả: phải báo nhập nhằng, không chọn bừa
    x = np.array([0.0, 1.0, 5.0, 10.0])
    y = x / x.max()
    method = infer_transform(x, y)["method"]
    assert "minmax" in method and "maxabs" in method


def test_distinguishes_zscore_ddof_variants():
    x = np.random.default_rng(3).normal(10, 2, 60)
    y = (x - x.mean()) / x.std(ddof=1)
    assert infer_transform(x, y)["method"] == "zscore (ddof=1)"
