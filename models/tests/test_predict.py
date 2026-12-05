import pytest

from src import config as C
from src.modeling import build_estimator, model_specs
from src.predict import LEVELS, predict_repository
from src.training import assemble_dataset, level_thresholds, split_dataset
from synthetic_data import make_processed, make_synthetic_raw


@pytest.fixture(scope="module")
def bundle():
    raw = make_synthetic_raw(n=300, seed=7)
    X, y, groups, _ = assemble_dataset(raw, make_processed(raw, "minmax"))
    tr, _ = split_dataset(groups)
    spec = next(s for s in model_specs(C.feature_columns()) if s.name == "Ridge")
    est = build_estimator(spec).fit(X.iloc[tr][spec.features], y.iloc[tr])
    t1, t2 = level_thresholds(y.iloc[tr])
    return {"model": est, "features": spec.features, "thresholds": [t1, t2],
            "top_features": [{"feature": "repo_age_days", "importance": 0.1}],
            "model_name": "Ridge"}


def test_predict_returns_valid_output(bundle):
    out = predict_repository({"primary_language": "Python", "topics": "ml, api",
                              "created_at": "2020-01-01", "pushed_at": "2024-01-01",
                              "open_issues_count": 5, "size_kb": 1200, "has_issues": True,
                              "has_wiki": False, "license_key": "mit", "default_branch": "main",
                              "description": "A tool", "languages": "Python"}, bundle=bundle)
    assert 0.0 <= out["popularity_score"] <= 1.0
    assert out["level"] in LEVELS
    assert out["warnings"] == []


def test_predict_warns_on_missing_fields_and_ignores_star_count(bundle):
    out = predict_repository({"primary_language": "Go", "star_count": 999999}, bundle=bundle)
    assert any("star_count" in w for w in out["warnings"])
    assert any("topics" in w for w in out["warnings"])


def test_predict_rejects_empty_input(bundle):
    with pytest.raises(ValueError):
        predict_repository({}, bundle=bundle)
