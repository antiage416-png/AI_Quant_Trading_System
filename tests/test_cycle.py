"""분해한 사이클(qts/engine/cycle.py) — M0 사이클(AutoTrader)과 같은 mock 입력에서 같은 주문 목록인지 대조하고,
각 단계를 따로 확인한다(PRD F-C3).
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from qts.backtest.data import weekday_calendar
from qts.config import Settings
from qts.data.panel import mock_panel
from qts.data.universe import QUANT_STOCKS
from qts.engine import cycle as C
from qts.engine.auto_trade import AutoTrader
from qts.store import Store
from qts.strategy.spec import StrategySpec, save_approved

SYMBOLS = [s["symbol"] for s in QUANT_STOCKS]
DAYS = weekday_calendar(2024, 2025).trading_days("2024-01-02", "2025-06-30")
PANEL = mock_panel(SYMBOLS, DAYS)


class FakeMarket:
    """고정 패널의 앞 `upto` 봉만 돌려주는 시세(네트워크 없음). advance() 로 하루씩 넘긴다."""

    def __init__(self, upto: int = 120):
        self.upto = upto
        self._candles = {sym: PANEL.to_candles(sym) for sym in SYMBOLS}

    def daily_candles(self, symbol, period=None, max_age_hours=None):
        return {"candles": self._candles[symbol][: self.upto], "source": "fixture"}

    def advance(self, n: int = 1):
        self.upto += n


def _settings(tmp_path, **kw) -> Settings:
    base = {
        "data_dir": tmp_path,
        "mode": "paper",
        "broker": "mock",
        "market_data_source": "mock",
        "initial_capital": 10_000_000.0,
        "per_trade_budget": 1_000_000.0,
        "risk_cooldown_min": 0,
        "risk_max_orders_per_day": 0,
        "risk_daily_loss_limit_pct": 0,
        "risk_sector_cap_pct": 0,  # M0 에는 섹터 상한이 없다(대조 기준). 섹터 상한은 tests/test_orders_cycle.py
        "strategy_id": "",
        "aggressive": False,
    }
    return replace(Settings.from_env(), **(base | kw))


def _orders(store: Store) -> list[tuple]:
    rows = store.conn.execute("SELECT symbol, side, qty, price, status, reason FROM orders ORDER BY id").fetchall()
    return [tuple(r) for r in rows]


def _trades(log: dict) -> list[tuple]:
    return sorted(
        (t["symbol"], t["action"], int(t["quantity"]), float(t["price"]), t["status"]) for t in log.get("trades") or []
    )


def _run_both(tmp_path, settings_kw: dict, cycles: int, signal_mode: str):
    s = _settings(tmp_path, **settings_kw)
    m0_store = Store(tmp_path / "m0.db", "u", s.initial_capital)
    new_store = Store(tmp_path / "new.db", "u", s.initial_capital)
    m0_market, new_market = FakeMarket(), FakeMarket()
    m0 = AutoTrader(s, store=m0_store, market=m0_market, broker=None)
    new = C.Cycle(s, store=new_store, market=new_market, broker=None, signal_mode=signal_mode)
    logs = []
    for _ in range(cycles):
        a, b = m0.run_cycle(), new.run_cycle()
        logs.append((a, b))
        m0_market.advance()
        new_market.advance()
    return m0_store, new_store, logs


MANUAL8 = {"symbol_source": "manual", "selected_symbols": SYMBOLS[:8]}


@pytest.mark.parametrize(
    ("settings_kw", "cycles", "need_sell"),
    [
        ({}, 25, False),  # 전략 없음: 기본 지표 점수
        ({"strategy_id": "ma-cross-basic"}, 25, False),  # 구 local-py 스펙
        ({"strategy_id": "momentum-breakout", **MANUAL8}, 25, False),
        ({"risk_max_orders_per_day": 3, "risk_max_position_pct": 5.0}, 25, False),  # 위험관리 게이트 작동
        ({"strategy_id": "ma-cross-basic", **MANUAL8}, 40, True),  # 매도 경로
        ({"sell_ratio": 0.5, **MANUAL8}, 40, True),  # 부분 매도
    ],
    ids=["default", "legacy-ma", "legacy-momentum-manual", "risk-limits", "ma-manual-sells", "partial-sells"],
)
def test_same_orders_as_m0_cycle(tmp_path, settings_kw, cycles, need_sell):
    m0_store, new_store, logs = _run_both(tmp_path, settings_kw, cycles=cycles, signal_mode="legacy")
    assert _orders(m0_store), "대조할 주문이 있어야 한다"
    if need_sell:
        assert any(o[1] == "sell" and o[4] == "filled" for o in _orders(m0_store))
    assert _orders(new_store) == _orders(m0_store)
    for a, b in logs:
        assert _trades(b) == _trades(a)
        assert [x["symbol"] for x in b["signals"]] == [x["symbol"] for x in a["signals"]]
        assert [x["action"] for x in b["signals"]] == [x["action"] for x in a["signals"]]
        # M4: 사이클 로그 risk.skipped 는 PRD §4.9 형식(reason=코드, detail=문구). M0 의 reason(문구)과 detail 을 대조
        assert [(x["symbol"], x["side"], x["detail"]) for x in b["risk"]["skipped"]] == [
            (x["symbol"], x["side"], x["reason"]) for x in a["risk"]["skipped"]
        ]
    assert new_store.cash == pytest.approx(m0_store.cash)
    assert new_store.positions() == m0_store.positions()


def test_custom_without_trend_filter_equals_m0_default(tmp_path):
    """custom 모드(임계값 +1/−1, 추세 필터 끔) = M0 의 '전략 없음' 기본 지표 점수 판단."""
    m0_store, new_store, _ = _run_both(tmp_path, {"custom_trend_filter": False}, cycles=15, signal_mode="custom")
    # 사유 문구만 다르다(custom 은 '사용자 설정: …' 판정 근거를 덧붙임) → 사유를 뺀 주문 목록 비교
    assert [o[:5] for o in _orders(new_store)] == [o[:5] for o in _orders(m0_store)]
    assert all("사용자 설정" in o[5] for o in _orders(new_store))


def test_custom_trend_filter_blocks_buys_below_ma20(tmp_path):
    s = _settings(tmp_path, custom_trend_filter=True)
    store = Store(tmp_path / "c.db", "u", s.initial_capital)
    cyc = C.Cycle(s, store=store, market=FakeMarket(), broker=None, signal_mode="custom")
    cyc.run_cycle(dry_run=True)
    snap = cyc.last_stages["snap"]
    for item in cyc.last_stages["scores"].items:
        if item.side == "buy":
            ind = snap.indicators[item.symbol]
            assert ind["current_price"] > ind["ma20"][-1]
    # 같은 데이터에서 추세 필터가 매수를 하나 이상 막았는지(필터가 실제로 작동)
    assert any("추세 필터: 현재가" in r for i in cyc.last_stages["scores"].items for r in i.reasons)


def _approved_spec(root, **kw) -> StrategySpec:
    spec = StrategySpec.model_validate(
        {
            "id": "cyc-test",
            "universe": SYMBOLS[:6],
            "entry": "sma(close, 5) > sma(close, 20)",
            "exit": "sma(close, 5) < sma(close, 20)",
            "indicator": "close / sma(close, 20) - 1",
            "position_sizing": {"max_symbols": 2},
            **kw,
        }
    )
    record = {"period": {}, "engine": "qts-1", "metrics": {}, "verdict": {"passed": True, "checks": []}}
    saved, _ = save_approved(spec, record, root)
    return saved


def test_spec_mode_follows_state_signals_and_max_symbols(tmp_path, monkeypatch):
    root = tmp_path / "strategies"
    spec = _approved_spec(root)
    monkeypatch.setattr(C, "latest_approved", lambda sid: spec if sid == spec.id else None)
    s = _settings(tmp_path, strategy_id=spec.id)
    store = Store(tmp_path / "s.db", "u", s.initial_capital)
    market = FakeMarket()
    cyc = C.Cycle(s, store=store, market=market, broker=None, signal_mode="spec")
    for _ in range(30):
        log = cyc.run_cycle()
        st = cyc.last_stages
        assert set(st["cand"].symbols) <= set(spec.universe)  # strict: universe 밖은 판단 안 함
        assert len(store.positions()) <= spec.position_sizing.max_symbols
        for item in st["scores"].items:
            held = item.symbol in st["state"].positions
            if item.side == "sell":
                assert held and item.state == 0
            if item.side == "buy":
                assert not held and item.state == 1
        assert log["settings"]["strategy"]["applied"] is True
        market.advance()
    assert _orders(store)


def test_spec_mode_without_approved_spec_does_not_buy(tmp_path):
    s = _settings(tmp_path, strategy_id="no-such-spec")
    store = Store(tmp_path / "n.db", "u", s.initial_capital)
    log = C.Cycle(s, store=store, market=FakeMarket(), broker=None, signal_mode="spec").run_cycle()
    assert _orders(store) == []
    assert "approved" in log["note"]


def test_spec_mode_stop_loss_and_reentry_block(tmp_path):
    spec = StrategySpec.model_validate(
        {
            "id": "stop-test",
            "universe": SYMBOLS[:1],
            "entry": "close > 0",
            "exit": "close < 0",
            "stops": {"stop_loss_pct": 5},
        }
    )
    d = C.spec_signal.decide(held=True, state=1, close=94.0, entry_price=100.0, stop_loss_pct=spec.stops.stop_loss_pct)
    assert d.action == "sell" and d.reason.startswith("손절")
    assert C.spec_signal.decide(held=True, state=1, close=96.0, entry_price=100.0, stop_loss_pct=5).action == "hold"
    assert (
        C.spec_signal.decide(
            held=False, state=1, close=96.0, entry_price=None, stop_loss_pct=5, stop_blocked=True
        ).action
        == "none"
    )
    assert C.spec_signal.decide(held=True, state=0, close=200.0, entry_price=100.0, stop_loss_pct=5).action == "sell"


def test_kill_switch_stops_before_data(tmp_path):
    s = _settings(tmp_path)
    store = Store(tmp_path / "k.db", "u", s.initial_capital)
    store.risk["kill_switch"] = True
    store.save()

    class Boom(FakeMarket):
        def daily_candles(self, *a, **k):
            raise AssertionError("비상 정지 중에는 시세를 받지 않는다")

    log = C.Cycle(s, store=store, market=Boom(), broker=None, signal_mode="custom").run_cycle()
    assert log["risk"]["halted"] is True and _orders(store) == []


def test_stage_dataclasses_are_independent(tmp_path):
    """단계 함수를 따로 불러도 된다: plan_orders 는 Scores 만으로 수량을 정한다."""
    s = _settings(tmp_path)
    store = Store(tmp_path / "p.db", "u", s.initial_capital)
    ctx = C.CycleContext(s, store, FakeMarket(), None, dry_run=True, signal_mode="custom")
    st = C.load_state(ctx)
    scores = C.Scores([C.ScoredSymbol("005930.KS", "삼성전자", 50_000.0, "매수", "buy", 3, ["t"])])
    plan = C.plan_orders(ctx, st, scores, C.Candidates(["005930.KS"]))
    assert [(o.symbol, o.side, o.qty) for o in plan.orders] == [
        ("005930.KS", "buy", int(1_000_000 * s.buy_ratio / 50_000))
    ]
    gate = C.risk_gate(ctx, st, C.MarketSnapshot({}, {}, {"005930.KS": 50_000.0}, []), plan)
    assert gate.approved and not gate.halted
    json.dumps(C.record(ctx, st, gate=gate, sub=C.submit(ctx, st, gate)), default=str)
