"""Vectorizer cho TF-IDF và One-Hot theo Hướng dẫn chuẩn hóa mục 6.
Dùng chung cho Pipeline huấn luyện (fit trong từng fold) và EDA (fit toàn dataset, EDA-only)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from .config import DESCRIPTION_MAX_FEATURES, LANGUAGES_MAX_FEATURES, TOPICS_MAX_FEATURES

TOPIC_TOKEN = r"(?u)\b[\w-]+\b"        # giữ 'machine-learning' như một token
LANGUAGE_TOKEN = r"(?u)\b[\w.+#-]+\b"  # giữ các ký hiệu như C++, C#, .NET


def topics_vectorizer(max_features=TOPICS_MAX_FEATURES):
    return TfidfVectorizer(lowercase=True, token_pattern=TOPIC_TOKEN, min_df=2,
                           max_features=max_features, dtype=np.float32, norm="l2")


def languages_vectorizer(max_features=LANGUAGES_MAX_FEATURES):
    return TfidfVectorizer(lowercase=True, token_pattern=LANGUAGE_TOKEN, min_df=2,
                           max_features=max_features, dtype=np.float32, norm="l2")


def description_vectorizer(max_features=DESCRIPTION_MAX_FEATURES):
    return TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2,
                           max_features=max_features, sublinear_tf=True, dtype=np.float32, norm="l2")


def primary_onehot():
    return OneHotEncoder(handle_unknown="ignore")
