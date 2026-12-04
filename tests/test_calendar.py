"""KRX 거래일 달력 — 연습 레포 day45 check_calendar_rules 예제 + 연도 미등록·미확인 처리."""

from __future__ import annotations

import logging
from datetime import date

import pytest

from qts.calendar import KrxCalendar, load_calendar


@pytest.fixture
def cal() -> KrxCalendar:
    return load_calendar()


def test_2025_has_242_trading_days(cal):
    assert len(cal.trading_days("2025-01-01", "2025-12-31")) == 242


def test_day45_next_trading_day(cal):
    assert cal.trading_days("2025-06-02", "2025-06-05") == [date(2025, 6, 2), date(2025, 6, 4), date(2025, 6, 5)]
    assert cal.next_trading_day("2025-06-02") == date(2025, 6, 4)  # 6/3 대통령 선거일
    assert cal.next_trading_day("2025-06-05") == date(2025, 6, 9)  # 주말 건너뜀
    with pytest.raises(ValueError, match="거래일이 아닙니다"):
        cal.next_trading_day("2025-06-03")
    assert cal.next_trading_day("2025-06-03", strict=False) == date(2025, 6, 4)


def test_day45_complete_dates(cal):
    cal.require_complete_dates(["2025-06-02", "2025-06-04", "2025-06-05"])
    with pytest.raises(ValueError, match="2025-06-04"):
        cal.require_complete_dates(["2025-06-02", "2025-06-05"])  # 누락은 다음 행으로 대신하지 않는다
    bad = {
        "중복": ["2025-06-02", "2025-06-04", "2025-06-04", "2025-06-05"],
        "역순": ["2025-06-05", "2025-06-04", "2025-06-02"],
        "휴장일 포함": ["2025-06-02", "2025-06-03", "2025-06-04", "2025-06-05"],
        "빈 목록": [],
    }
    for label, dates in bad.items():
        with pytest.raises(ValueError):
            cal.require_complete_dates(dates)
            pytest.fail(label)
    with pytest.raises(ValueError):
        cal.require_complete_dates(["2025-6-2"])  # 잘못된 형식은 숨기지 않는다


def test_unregistered_year_is_error(cal):
    with pytest.raises(ValueError, match="등록되지 않았습니다"):
        cal.is_trading_day("2020-12-30")


def test_end_of_registered_years_returns_none():
    cal = KrxCalendar({date(2025, 12, 31): "연말"}, [2025])
    assert cal.next_trading_day("2025-12-30") is None


def test_unverified_year_warns(cal, caplog):
    with caplog.at_level(logging.WARNING, logger="qts.calendar"):
        assert cal.next_trading_day("2026-12-30") == date(2027, 1, 4)  # 2027 은 미확인 초안
    assert "미확인" in caplog.text


def test_weekend_holiday_rejected():
    with pytest.raises(ValueError, match="주말"):
        KrxCalendar({date(2025, 6, 7): "토요일"}, [2025])


def test_registered_holidays_2021_2027():
    """M3 후속: 2021~2024 확인 등록, 2026 제헌절 휴장 확인(verified), 2027 은 KRX 공지 전 초안(미확인)."""
    import json

    from qts.calendar import load_calendar
    from qts.config import CONFIG_DIR

    cal = load_calendar()
    assert {2021, 2022, 2023, 2024, 2025, 2026, 2027} <= set(cal.years)
    assert cal.unverified_years == frozenset({2027})
    counts = {y: len(cal.trading_days(f"{y}-01-01", f"{y}-12-31")) for y in (2021, 2022, 2023, 2024, 2025)}
    assert counts == {2021: 248, 2022: 246, 2023: 245, 2024: 244, 2025: 242}
    assert not cal.is_trading_day("2026-07-17")  # 제헌절(2026 공휴일 재지정, KRX 2026-05-20 발표)
    # Yahoo 결측일은 휴장일이 아니다(정상 거래일)
    gaps = json.loads((CONFIG_DIR / "krx_holidays.json").read_text(encoding="utf-8"))["_known_data_gaps"]
    for day in (k for k in gaps if not k.startswith("_")):
        assert cal.is_trading_day(day), day
