"""OHLCV 패널 — 캔들 변환(KST 날짜), 같은 날 중복 거부, 거래정지 표시, 데이터 해시."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from qts.calendar import KrxCalendar
from qts.data.panel import mock_panel, panel_from_candles

KST = timezone(timedelta(hours=9))


def candle(day: str, close: float, hour: int = 9, volume: float = 100.0) -> dict:
    t = datetime.fromisoformat(day).replace(hour=hour, tzinfo=KST)
    return {"time": int(t.timestamp()), "open": close, "high": close, "low": close, "close": close, "volume": volume}


def test_candles_to_kst_dates_and_halt_flag():
    p = panel_from_candles({"A.KS": [candle("2025-06-02", 100), candle("2025-06-04", 101, volume=0)]})
    assert [d.isoformat() for d in p.dates] == ["2025-06-02", "2025-06-04"]
    assert p.halted["A.KS"].tolist() == [False, True]


def test_duplicate_day_is_rejected_not_overwritten():
    with pytest.raises(ValueError, match="2건"):
        panel_from_candles({"A.KS": [candle("2025-06-02", 100, hour=9), candle("2025-06-02", 101, hour=15)]})


def test_mock_panel_deterministic_and_hash():
    days = KrxCalendar({}, [2025]).trading_days("2025-01-01", "2025-03-31")
    a, b = mock_panel(["005930.KS"], days), mock_panel(["005930.KS"], days)
    assert a.data_hash() == b.data_hash()
    assert a.close.equals(b.close)
    assert mock_panel(["000660.KS"], days).data_hash() != a.data_hash()
