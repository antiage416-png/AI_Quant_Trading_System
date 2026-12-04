"""3단 기간 분할 — 연습 레포 day46 check_split 예제 + 다종목(group_col)·설정 해시."""

from __future__ import annotations

import pandas as pd
import pytest

from qts.validation.split import periods_hash, split_by_period, validate_periods

PERIODS = {
    "development": {"start": "2025-01-02", "end": "2025-06-30"},
    "validation": {"start": "2025-07-01", "end": "2025-09-30"},
    "final_evaluation": {"start": "2025-10-01", "end": "2025-12-30"},
}
DATES = ["2025-01-02", "2025-06-30", "2025-07-01", "2025-09-30", "2025-10-01", "2025-12-30"]


@pytest.fixture
def sample() -> pd.DataFrame:
    return pd.DataFrame({"date": DATES, "row_id": [1, 2, 3, 4, 5, 6]})


def test_day46_boundaries(sample):
    before = sample.copy(deep=True)
    parts = split_by_period(sample, PERIODS)
    assert {k: v["row_id"].tolist() for k, v in parts.items()} == {
        "development": [1, 2],
        "validation": [3, 4],
        "final_evaluation": [5, 6],
    }
    pd.testing.assert_frame_equal(sample, before)  # 입력 보존


@pytest.mark.parametrize(
    "make",
    [
        lambda s: s.iloc[::-1].reset_index(drop=True),  # 역순
        lambda s: pd.concat([s.iloc[:1], s], ignore_index=True),  # 중복
        lambda s: pd.concat([s, pd.DataFrame({"date": ["2026-01-02"], "row_id": [7]})], ignore_index=True),  # 범위 밖
        lambda s: s.assign(date=s["date"].mask(s.index == 0, "")),  # 결측
        lambda s: s.iloc[:2],  # 빈 구간
    ],
)
def test_day46_invalid_inputs(sample, make):
    with pytest.raises(ValueError):
        split_by_period(make(sample), PERIODS)


def test_multi_symbol_long_table():
    frame = pd.DataFrame({"date": DATES + DATES, "symbol": ["005930.KS"] * 6 + ["000660.KS"] * 6, "row_id": range(12)})
    parts = split_by_period(frame, PERIODS, group_col="symbol")
    assert [len(p) for p in parts.values()] == [4, 4, 4]
    assert set(parts["validation"]["symbol"]) == {"005930.KS", "000660.KS"}
    dup = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="005930"):
        split_by_period(dup, PERIODS, group_col="symbol")


def test_periods_validation_and_hash():
    assert periods_hash(PERIODS) == periods_hash(dict(PERIODS))
    changed = {**PERIODS, "validation": {"start": "2025-07-01", "end": "2025-09-29"}}
    assert periods_hash(changed) != periods_hash(PERIODS)
    with pytest.raises(ValueError, match="겹치"):
        validate_periods({**PERIODS, "validation": {"start": "2025-06-30", "end": "2025-09-30"}})
    with pytest.raises(ValueError):
        validate_periods({"development": PERIODS["development"], "validation": PERIODS["validation"]})
