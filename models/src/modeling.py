"""Định nghĩa các mô hình và Pipeline tiền xử lý (mục 3.4, 3.5 kế hoạch).

Mọi bước fit (imputer, scaler, one-hot, TF-IDF, polynomial) nằm trong Pipeline,
nên khi cross-validation hoặc tuning, các bước này chỉ học từ fold train.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from . import config as C


@dataclass
class ModelSpec:
    name: str
    estimator: object
    features: list[str]
    grid: dict = field(default_factory=dict)
    poly: bool = False


def model_specs(all_features: list[str]) -> list[ModelSpec]:
    all_features = list(all_features)
    degrees = list(range(1, C.MAX_POLY_DEGREE + 1))
    return [
        # Baseline: một feature có ý nghĩa
        ModelSpec("Simple Linear", LinearRegression(), ["repo_age_days"]),
        ModelSpec("Multiple Linear", LinearRegression(), all_features),
        # Polynomial + Ridge để kiểm soát overfitting khi tăng bậc
        ModelSpec(
            "Polynomial Ridge", Ridge(), all_features,
            grid={"pre__num__poly__degree": degrees, "model__alpha": [0.1, 1, 10, 100]},
            poly=True,
        ),
        ModelSpec("Ridge", Ridge(), all_features, grid={"model__alpha": [0.01, 0.1, 1, 10, 100]}),
        ModelSpec(
            "Random Forest",
            RandomForestRegressor(n_estimators=300, random_state=C.RANDOM_STATE, n_jobs=1),
            all_features,
            grid={"model__max_depth": [8, 16, None], "model__min_samples_leaf": [5, 20]},
        ),
    ]


def build_preprocessor(features: list[str], poly: bool = False) -> ColumnTransformer:
    num_cols = [f for f in features if f in C.NUMERIC_FEATURES]
    cat_cols = [f for f in features if f in C.CATEGORICAL_FEATURES]
    txt_cols = [f for f in features if f == C.TEXT_FEATURE]

    num_steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    if poly:
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    transformers = [("num", Pipeline(num_steps), num_cols)]

    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=C.MIN_CATEGORY_FREQ)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    if txt_cols:
        transformers.append((
            "txt",
            TfidfVectorizer(max_features=C.TFIDF_MAX_FEATURES, token_pattern=r"\S+"),
            C.TEXT_FEATURE,
        ))
    return ColumnTransformer(transformers, remainder="drop")


def build_estimator(spec: ModelSpec) -> Pipeline:
    return Pipeline([
        ("pre", build_preprocessor(spec.features, poly=spec.poly)),
        ("model", clone(spec.estimator)),
    ])
