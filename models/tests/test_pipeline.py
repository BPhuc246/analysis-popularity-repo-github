import numpy as np
import pytest

from src import config as C
from src.modeling import build_estimator, model_specs
from src.training import assemble_dataset, level_thresholds, split_dataset
from src.data_validation import validate_processed
from synthetic_data import make_processed, make_synthetic_raw


@pytest.fixture(scope="module")
def dataset():
    raw = make_synthetic_raw(n=300, seed=1)
    proc = make_processed(raw, "zscore")
    X, y, groups, ids = assemble_dataset(raw, proc)
    tr, te = split_dataset(groups)
    return raw, proc, X, y, groups, ids, tr, te


def test_split_is_disjoint_and_sized(dataset):
    _, _, X, _, _, _, tr, te = dataset
    assert set(tr).isdisjoint(te)
    assert len(te) == pytest.approx(0.2 * len(X), abs=2)


def test_every_model_fits_and_predicts_without_nan(dataset):
    _, _, X, y, _, _, tr, te = dataset
    for spec in model_specs(C.feature_columns()):
        est = build_estimator(spec)
        est.fit(X.iloc[tr][spec.features], y.iloc[tr])
        pred = est.predict(X.iloc[te][spec.features])
        assert np.isfinite(pred).all(), spec.name


def test_grid_keys_are_valid_pipeline_params(dataset):
    for spec in model_specs(C.feature_columns()):
        est = build_estimator(spec)
        valid = est.get_params()
        for key in spec.grid:
            assert key in valid, f"{spec.name}: {key} không tồn tại trong Pipeline"


def test_scaler_sees_only_training_rows(dataset):
    """Chống data leakage: StandardScaler phải fit đúng số dòng Train, không phải toàn bộ dữ liệu."""
    _, _, X, y, _, _, tr, _ = dataset
    spec = next(s for s in model_specs(C.feature_columns()) if s.name == "Multiple Linear")
    est = build_estimator(spec).fit(X.iloc[tr][spec.features], y.iloc[tr])
    scaler = est.named_steps["pre"].named_transformers_["num"].named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(tr)


def test_target_not_in_features(dataset):
    _, _, X, _, _, _, _, _ = dataset
    assert "popularity_score" not in X.columns


def test_thresholds_are_ordered(dataset):
    _, _, _, y, _, _, tr, _ = dataset
    t1, t2 = level_thresholds(y.iloc[tr])
    assert t1 < t2


def test_validation_detects_zscore_version(dataset):
    raw, proc, *_ = dataset
    rep = validate_processed(raw, proc, "zscore")
    assert rep["dominant_method"].startswith("zscore")
    assert rep["binned_columns"] == ["star_bin", "forks_bin"]
