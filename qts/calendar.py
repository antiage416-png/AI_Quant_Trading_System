# 출처: ai-quant-learning exercises/execution-day45/check_calendar_rules.py,
#       exercises/execution-day45/check_saved_data.py(build_calendar), exercises/quality-day34/check_calendar.py(HOLIDAYS)
#       @ 56c6707
# 변경: 절대경로·소스코드 파싱(ast)으로 휴장일을 읽던 방식 → config/krx_holidays.json(연도별),
#       2025년 고정 → 등록된 모든 연도, pandas 대신 표준 date. 판정 규칙(누락·중복·순서·범위 오류,
#       달력 끝이면 다음 거래일 None)은 그대로.
"""KRX 거래일 달력 (PRD F-D2).

거래일 = 평일 − 휴장일(config/krx_holidays.json). 휴장일이 등록되지 않은 연도는 추정하지 않고 오류를 낸다.
데이터 누락(거래일인데 행이 없음)과 휴장일(원래 거래가 없음)을 구분한다.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

from .config import CONFIG_DIR

logger = logging.getLogger(__name__)


def to_date(value) -> date:
    """'YYYY-MM-DD' 문자열·date·datetime·pandas Timestamp → date. 잘못된 날짜는 숨기지 않고 오류."""
    if hasattr(value, "date") and callable(value.date):  # datetime / pandas.Timestamp
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


class KrxCalendar:
    def __init__(self, holidays: dict[date, str], years: Iterable[int], unverified_years: Iterable[int] = ()):
        self.holidays = dict(holidays)
        self.years = frozenset(int(y) for y in years)
        self.unverified_years = frozenset(int(y) for y in unverified_years)
        if not self.years:
            raise ValueError("등록된 연도가 없습니다.")
        for d in self.holidays:
            if d.year not in self.years:
                raise ValueError(f"휴장일 {d} 의 연도가 등록 연도 밖입니다.")
            if d.weekday() >= 5:
                raise ValueError(f"휴장일 {d} 는 주말입니다(평일만 적는다).")

    # ── 기본 판정 ───────────────────────────────────────────────────────
    def _require_year(self, d: date) -> None:
        if d.year not in self.years:
            raise ValueError(f"{d.year}년 휴장일이 등록되지 않았습니다 — config/krx_holidays.json 확인")

    def is_trading_day(self, value) -> bool:
        d = to_date(value)
        self._require_year(d)
        return d.weekday() < 5 and d not in self.holidays

    def trading_days(self, start, end) -> list[date]:
        """start~end(양끝 포함) 거래일 목록."""
        s, e = to_date(start), to_date(end)
        if s > e:
            raise ValueError("시작일이 종료일보다 늦습니다.")
        out, d = [], s
        while d <= e:
            if self.is_trading_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def next_trading_day(self, value, strict: bool = True) -> date | None:
        """value 다음 거래일. 등록된 마지막 연도를 넘어가면 확인할 수 없으므로 None.

        strict=True 면 value 자체가 거래일이어야 한다(신호일은 거래일이어야 함, 원본 규칙).
        """
        d = to_date(value)
        if strict and not self.is_trading_day(d):
            raise ValueError(f"신호일 {d} 은 거래일이 아닙니다.")
        nxt = d + timedelta(days=1)
        while nxt.year in self.years:
            if self.is_trading_day(nxt):
                if nxt.year in self.unverified_years:
                    logger.warning(
                        "%d년 휴장일은 미확인 초안입니다 — 다음 거래일 %s 를 KRX 공지로 확인하세요", nxt.year, nxt
                    )
                return nxt
            nxt += timedelta(days=1)
        return None

    def require_complete_dates(self, observed: Iterable, start=None, end=None) -> None:
        """관측 날짜가 [start, end] 구간 거래일과 정확히 같은지 검사. 누락을 거래정지로 단정하거나 채우지 않는다.

        start/end 를 주지 않으면 관측 날짜의 처음·끝을 쓴다.
        """
        dates = [to_date(v) for v in observed]
        if not dates:
            raise ValueError("관측 날짜가 비어 있습니다.")
        if len(set(dates)) != len(dates):
            raise ValueError("관측 날짜가 중복되었습니다.")
        if any(a >= b for a, b in zip(dates, dates[1:], strict=False)):
            raise ValueError("관측 날짜가 시간순이 아닙니다.")
        expected = set(self.trading_days(start or dates[0], end or dates[-1]))
        got = set(dates)
        missing = sorted(d.isoformat() for d in expected - got)
        unexpected = sorted(d.isoformat() for d in got - expected)
        if missing or unexpected:
            raise ValueError(f"누락 거래일: {missing} / 기준 밖 날짜: {unexpected}")


def load_calendar(path: Path | None = None) -> KrxCalendar:
    path = Path(path) if path else CONFIG_DIR / "krx_holidays.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    holidays: dict[date, str] = {}
    years, unverified = [], []
    for key, entry in raw.items():
        if key.startswith("_"):
            continue
        year = int(key)
        years.append(year)
        if not entry.get("verified"):
            unverified.append(year)
        for day, reason in (entry.get("dates") or {}).items():
            d = date.fromisoformat(day)
            if d in holidays:
                raise ValueError(f"휴장일 중복: {d}")
            holidays[d] = str(reason)
    return KrxCalendar(holidays, years, unverified)
