"""Parse và chuẩn hóa giá trị: list (JSON/Python/CSV), boolean, phân loại."""
from __future__ import annotations

import ast
import json
import re

import numpy as np

MISSING_LABEL = "(thiếu)"
_TRUE = {"true", "1", "1.0", "yes"}
_FALSE = {"false", "0", "0.0", "no"}


def is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def parse_list(value):
    """Trả về (danh_sách, hợp_lệ). Chuỗi JSON/Python/CSV đều được hỗ trợ.

    Chuỗi bắt đầu bằng [ hoặc { mà không parse được được đánh dấu hợp_lệ = False,
    không được đếm như một phần tử.
    """
    if isinstance(value, (list, tuple, set)):
        return list(value), True
    if isinstance(value, dict):
        return list(value.keys()), True
    if is_missing(value):
        return [], True
    text = str(value).strip()
    if text[0] in "[{":
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(parsed, dict):
                return list(parsed.keys()), True
            if isinstance(parsed, (list, tuple)):
                return list(parsed), True
        return [], False
    return [t.strip() for t in text.split(",") if t.strip()], True


def parse_bool(value):
    """Trả về (giá trị hoặc None, hợp lệ). Không phân biệt hoa thường."""
    if is_missing(value):
        return None, True
    if isinstance(value, (bool, np.bool_)):
        return bool(value), True
    s = str(value).strip().lower()
    if s in _TRUE:
        return True, True
    if s in _FALSE:
        return False, True
    return None, False


def clean_text(value) -> str:
    """Bỏ khoảng trắng thừa; giá trị rỗng thành nhãn '(thiếu)'."""
    if is_missing(value):
        return MISSING_LABEL
    return re.sub(r"\s+", " ", str(value)).strip()
