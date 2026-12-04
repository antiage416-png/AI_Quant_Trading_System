"""백테스트 입력 준비 — 시세 패널·거래일 달력·신호.

- yahoo/kis: 실제 일봉 + KRX 달력(config/krx_holidays.json). 휴장일이 등록되지 않은 연도는 오류(추정 금지).
- mock: 결정적 합성 일봉(`mock_panel`) + **합성 평일 달력**(휴장일 없음). 합성 데이터이므로 결과에 그렇게 표시한다.
신호는 계산 구간 앞의 워밍업 구간까지 포함한 전체 이력으로 계산한 뒤 엔진에 넘긴다(앞 구간 데이터만 사용).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from ..calendar import KrxCalendar, load_calendar, to_date
from ..data.market_data import MarketData
from ..data.panel import PricePanel, mock_panel, panel_from_candles
from ..strategy.signals import build_signals

WARMUP_CALENDAR_DAYS = 200  # 지표 워밍업(MA60 + 여유)용 시작일 이전 기간
SYNTHETIC_NOTE = "합성 평일 달력(휴장일 없음) — mock 데이터 전용"


def weekday_calendar(first_year: int, last_year: int) -> KrxCalendar:
    """휴장일 없는 평일 달력(합성 데이터 전용). 모든 연도를 '미확인'으로 표시한다."""
    years = range(first_year, last_year + 1)
    return KrxCalendar({}, years, unverified_years=years)


def _period_for(start: date) -> str:
    days = (date.today() - start).days
    for period, limit in (("1y", 365), ("2y", 730), ("5y", 1825)):
        if days <= limit:
            return period
    return "10y"


def warmup_days_for(bars: int) -> int:
    """필요 봉 수 → 시작일 이전 달력일(거래일 ≈ 달력일 × 0.68, 연휴 여유 30일). 최소 WARMUP_CALENDAR_DAYS."""
    return max(WARMUP_CALENDAR_DAYS, int(bars * 1.5) + 30)


def load_inputs(
    settings, symbols: list[str], start, end, *, warmup_days: int | None = None
) -> tuple[PricePanel, KrxCalendar, list[str]]:
    """(패널, 달력, 메모). 패널은 워밍업 구간 ~ end 까지. warmup_days 는 스펙 lookback 에 맞춰 늘릴 수 있다(M2)."""
    s, e = to_date(start), to_date(end)
    warm = s - timedelta(days=warmup_days or WARMUP_CALENDAR_DAYS)
    if settings.market_data_source == "mock":
        cal = weekday_calendar(warm.year, e.year)
        days = cal.trading_days(warm, e)
        return mock_panel(symbols, days), cal, [SYNTHETIC_NOTE]
    cal = load_calendar()
    cal.trading_days(s, e)  # 등록되지 않은 연도면 여기서 오류
    market = MarketData(settings, _market_client(settings))
    period = _period_for(warm)
    candles = {sym: market.daily_candles(sym, period=period).get("candles") or [] for sym in symbols}
    panel = panel_from_candles(candles)
    keep = (panel.close.index >= pd.Timestamp(warm)) & (panel.close.index <= pd.Timestamp(e))
    frames = {f: getattr(panel, f).loc[keep] for f in ("open", "high", "low", "close", "volume")}
    return PricePanel(**frames), cal, [f"시세 {settings.market_data_source} period={period}"]


def _market_client(settings):
    from ..broker import build_market_client

    return build_market_client(settings)


def signals_for(panel: PricePanel, spec: dict | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_signals(panel.close, spec)
