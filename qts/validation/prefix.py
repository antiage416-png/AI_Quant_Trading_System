# 출처: ai-quant-learning exercises/leakage-day47/check_prefix.py(find_changed_prefixes) @ 56c6707
# 변경: pandas 표 전용 → 리스트·튜플·Series·DataFrame 결과 모두 비교, 함수 이름·인자 일반화.
"""접두사 불변 검사 (PRD F-V1) — 미래 자료 누수 탐지.

"앞 N행만 입력해 처음부터 다시 계산한 값 = 전체로 계산한 값의 앞 N행" 이어야 한다.
전체 결과를 자르기만 하지 않고, 매번 **입력 자체를 잘라** 다시 계산한다.
새 지표·DSL 함수·피처를 추가하면 tests/test_prefix_invariance.py 의 등록부에 넣는다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pandas as pd


def _head(data, count: int):
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return data.iloc[:count].copy()
    return list(data[:count])


def _length(data) -> int:
    return len(data)


def _same(a, b) -> bool:
    """None·NaN 위치까지 포함해 정확히 같은지."""
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        except AssertionError:
            return False
        return True
    if isinstance(a, pd.Series) or isinstance(b, pd.Series):
        try:
            pd.testing.assert_series_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        except AssertionError:
            return False
        return True
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _head_of_result(result, count: int):
    """계산 결과의 앞 count 행. 튜플(여러 계열을 돌려주는 지표)은 계열마다 자른다."""
    if isinstance(result, tuple):
        return tuple(_head_of_result(r, count) for r in result)
    return _head(result, count)


def find_changed_prefixes(data, calculator: Callable, cut_points: Sequence[int]) -> list[int]:
    """calculator(data) 를 앞 N행 입력으로 다시 계산했을 때 전체 계산의 앞 N행과 달라지는 N 목록. 빈 목록이면 통과."""
    total = _length(data)
    full = calculator(_head(data, total))
    changed = []
    for count in cut_points:
        if not isinstance(count, int) or not 1 <= count < total:
            raise ValueError("비교 행 수는 1 이상 전체 행 수 미만이어야 합니다.")
        limited = calculator(_head(data, count))
        if not _same(limited, _head_of_result(full, count)):
            changed.append(count)
    return changed
