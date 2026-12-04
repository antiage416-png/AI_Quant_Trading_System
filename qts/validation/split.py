# 출처: ai-quant-learning exercises/split-day46/check_split.py @ 56c6707
# 변경: 코드에 박힌 PERIODS(2025년) → 인자로 받는 구간 설정 + 설정 해시, 1종목 가정 → group_col(종목) 지원.
#       검사 규칙(결측·중복·역순 거부, 각 행 정확히 한 구간, 빈 구간 거부, 재결합 = 원본)은 그대로.
"""3단 기간 분할 (PRD F-V2): 개발 / 검증 / 최종 평가.

구간 경계는 설정으로 받고, `periods_hash()` 로 고정 여부를 기록한다. 수익률을 보고 경계를 바꾸지 않는다.
periods 형식: {"development": {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}, "validation": {...},
"final_evaluation": {...}} (순서대로, 양끝 포함).
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

PERIOD_KEYS = ("development", "validation", "final_evaluation")


def validate_periods(periods: dict) -> None:
    """세 구간이 모두 있고, 각 구간 start ≤ end, 앞 구간 end < 뒤 구간 start 인지 확인한다."""
    if tuple(periods) != PERIOD_KEYS:
        raise ValueError(f"구간 키는 순서대로 {PERIOD_KEYS} 이어야 합니다: {tuple(periods)}")
    bounds = []
    for key in PERIOD_KEYS:
        start = pd.Timestamp(periods[key]["start"])
        end = pd.Timestamp(periods[key]["end"])
        if start > end:
            raise ValueError(f"{key}: 시작일이 종료일보다 늦습니다.")
        bounds.append((start, end))
    for (_, prev_end), (next_start, _) in zip(bounds, bounds[1:], strict=False):
        if not prev_end < next_start:
            raise ValueError("구간이 겹치거나 순서가 잘못되었습니다.")


def periods_hash(periods: dict) -> str:
    """구간 설정의 sha256(앞 16자). 결과 보고서에 남겨 경계가 바뀌지 않았음을 확인한다."""
    canonical = json.dumps(periods, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _check_dates(dates: pd.Series, label: str) -> None:
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{label}날짜에 결측 또는 중복이 있습니다.")
    if not dates.is_monotonic_increasing:
        raise ValueError(f"{label}날짜가 시간순이 아닙니다.")


def split_by_period(
    frame: pd.DataFrame, periods: dict, date_col: str = "date", group_col: str | None = None
) -> dict[str, pd.DataFrame]:
    """date 열을 가진 표를 세 구간으로 나눈다. 잘못된 순서를 몰래 정렬하거나 범위 밖 행을 조용히 버리지 않는다.

    group_col(예: "symbol")을 주면 날짜 결측·중복·순서 검사를 종목별로 한다(다종목 긴 표).
    """
    validate_periods(periods)
    if frame.empty or date_col not in frame.columns:
        raise ValueError("날짜 열이 있는 비어 있지 않은 표가 필요합니다.")
    # 빈 문자열 등 잘못된 날짜는 결측(NaT)으로 바꿔 아래 검사에서 거부한다.
    dates = pd.to_datetime(frame[date_col], format="%Y-%m-%d", errors="coerce")
    if group_col is None:
        _check_dates(dates, "")
    else:
        if group_col not in frame.columns or frame[group_col].isna().any():
            raise ValueError(f"{group_col} 열이 없거나 결측이 있습니다.")
        for key, idx in frame.groupby(group_col, sort=False).groups.items():
            _check_dates(dates.loc[idx], f"[{key}] ")

    # 각 열은 그 구간(양끝 포함)에 들어가는 행이면 True.
    membership = pd.DataFrame(
        {key: dates.between(periods[key]["start"], periods[key]["end"], inclusive="both") for key in PERIOD_KEYS}
    )
    # 합이 0 이면 범위 밖·구간 사이 누락, 2 이상이면 중복 배정.
    if not membership.sum(axis=1).eq(1).all():
        raise ValueError("각 행은 정확히 한 구간에 속해야 합니다. 경계와 날짜 범위를 확인하세요.")
    parts = {key: frame.loc[membership[key].to_numpy()].copy() for key in PERIOD_KEYS}
    if any(part.empty for part in parts.values()):
        raise ValueError("비어 있는 구간이 있습니다. 세 구간의 자료가 모두 필요합니다.")

    # 원래 행 순서로 재결합한 표가 입력과 같은지(행 손실·복제 없음) 확인한다.
    restored = pd.concat(parts.values()).sort_index(kind="stable")
    pd.testing.assert_frame_equal(restored, frame.sort_index(kind="stable"))
    return parts
