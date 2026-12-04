"""live 모드 테스트 공용 도구 — 실제 KRX 달력에 맞춘 합성 일봉, 가짜 시계, MockBroker 로 만든 사이클."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

from qts.broker.mock import MockBroker
from qts.broker.settings import OrderConfig
from qts.calendar import KST, load_calendar
from qts.config import Settings
from qts.data.panel import mock_panel
from qts.data.universe import QUANT_STOCKS
from qts.engine import cycle as C
from qts.store import Store

CAL = load_calendar()
SYMBOLS = [s["symbol"] for s in QUANT_STOCKS]
DAYS = CAL.trading_days("2026-01-02", "2026-12-03")
PANEL = mock_panel(SYMBOLS, DAYS)
CANDLES = {sym: PANEL.to_candles(sym) for sym in SYMBOLS}
SEMIS = [s["symbol"] for s in QUANT_STOCKS if s["sector"] == "반도체"][:3]


def kst(y, m, d, hh, mm, ss=0) -> datetime:
    return datetime(y, m, d, hh, mm, ss, tzinfo=KST).astimezone(UTC)


class Clock:
    """가짜 시계. sleep() 은 시간을 그만큼 앞으로 민다(run-day 하루를 즉시 돈다)."""

    def __init__(self, t: datetime):
        self.t = t
        self.slept: list[float] = []

    def __call__(self) -> datetime:
        return self.t

    def sleep(self, sec: float) -> None:
        self.slept.append(sec)
        self.t += timedelta(seconds=sec)

    def advance(self, **kw) -> None:
        self.t += timedelta(**kw)


class FakeMarket:
    """2026-12-03 까지의 합성 일봉 + 현재가(= 마지막 종가 × quote_factor). extra 로 '오늘 미완성 봉'을 붙일 수 있다."""

    def __init__(self, candles=None, quote_factor: float = 1.0):
        self.candles = {k: list(v) for k, v in (candles or CANDLES).items()}
        self.quote_factor = quote_factor
        self.quotes: dict[str, float] = {}
        self.fail_quotes: set[str] = set()

    def daily_candles(self, symbol, period=None, max_age_hours=None):
        return {"candles": self.candles[symbol], "source": "fixture"}

    def quote(self, symbol):
        if symbol in self.fail_quotes:
            raise RuntimeError("현재가 조회 실패(모의)")
        px = self.quotes.get(symbol) or self.candles[symbol][-1]["close"] * self.quote_factor
        return {"symbol": symbol, "price": float(px), "source": "fixture"}


def live_settings(tmp_path, **kw) -> Settings:
    base = {
        "data_dir": tmp_path,
        "mode": "live",
        "broker": "mock",
        "market_data_source": "mock",
        "initial_capital": 10_000_000.0,
        "per_trade_budget": 1_000_000.0,
        "risk_cooldown_min": 30,
        "risk_max_orders_per_day": 20,
        "risk_daily_loss_limit_pct": 3.0,
        "risk_sector_cap_pct": 50.0,
        "symbol_source": "manual",
        "selected_symbols": SEMIS,
        "signal_mode": "custom",
        "custom_buy_score": -99,  # 모든 대상 종목을 매수 판단(주문 경로 시험용)
        "custom_sell_score": -100,
        "custom_trend_filter": False,
        "strategy_id": "",
        "aggressive": False,
        "kis_enforce_market_hours": True,
    }
    return replace(Settings(), **(base | kw))


def live_cycle(tmp_path, clock: Clock, *, market=None, broker=None, cfg=None, **settings_kw):
    s = live_settings(tmp_path, **settings_kw)
    store = Store(tmp_path / "live.db", s.user_id, s.initial_capital)
    broker = broker or MockBroker(s.initial_capital, clock=clock)
    cyc = C.Cycle(
        s,
        store=store,
        market=market or FakeMarket(),
        broker=broker,
        signal_mode=s.signal_mode,
        order_cfg=cfg or OrderConfig.load(),
        calendar=CAL,
        clock=clock,
    )
    cyc.orders.monotonic = lambda: 0.0
    return cyc
