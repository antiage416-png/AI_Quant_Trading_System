"""주문·체결 계층 시나리오 (PRD F-O2~F-O8, F-R3) — MockBroker 와 가짜 시계, 네트워크 없음.

KIS 응답 모의 시나리오: 성공 · 거부 · 타임아웃(접수됨/안 됨) · 중복 후보 · 빈 체결 목록(모의투자) · 미체결 자동 취소 · 소멸.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from qts.broker import orders as O
from qts.broker.mock import MockBroker
from qts.broker.settings import OrderConfig
from qts.engine.execution import OrderManager, slippage_pct
from qts.risk import risk_guard
from qts.store import Store

T0 = datetime(2026, 12, 4, 0, 0, 30, tzinfo=UTC)  # 2026-12-04 09:00:30 KST


class Clock:
    def __init__(self, t=T0):
        self.t = t
        self.mono = 0.0

    def __call__(self):
        return self.t

    def advance(self, **kw):
        self.t += timedelta(**kw)


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    store = Store(tmp_path / "e.db", "u", 10_000_000)
    broker = MockBroker(10_000_000, clock=clock)
    mgr = OrderManager(store, broker, OrderConfig.load(), clock=clock, monotonic=lambda: clock.mono)
    return clock, store, broker, mgr


def _submit(mgr, symbol="005930.KS", side="buy", qty=10, price=71_100, before=0, ref=71_000):
    return mgr.submit(
        symbol=symbol,
        name="종목",
        side=side,
        qty=qty,
        limit_price=price,
        ref_price=ref,
        signal_price=70_000,
        holdings_before=before,
        cycle_id=None,
    )


# ── 성공 → 체결 ─────────────────────────────────────────────────────────
def test_accepted_then_filled_with_slippage(env):
    clock, store, broker, mgr = env
    o = _submit(mgr)
    assert o.status == O.ACCEPTED and o.kis_order_no and o.submitted_at
    assert mgr.bot_quantities() == {}  # 접수는 체결이 아니다(F-O7)
    clock.advance(minutes=2)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.FILLED and o.filled_qty == 10 and o.fill_source == "broker"
    assert o.slippage_pct == pytest.approx(slippage_pct("buy", 71_000, 71_100)) == pytest.approx(0.1408, abs=1e-4)
    assert o.extra["gap_vs_signal_pct"] == pytest.approx((71_100 / 70_000 - 1) * 100, abs=1e-4)
    assert sm["filled"] == 1 and sm["slippage_pct"] == [o.slippage_pct]
    assert mgr.bot_quantities() == {"005930.KS": 10}


def test_slippage_sign_plus_is_unfavorable():
    assert slippage_pct("buy", 100, 101) == pytest.approx(1.0)
    assert slippage_pct("sell", 100, 99) == pytest.approx(1.0)
    assert slippage_pct("sell", 100, 101) == pytest.approx(-1.0)


# ── 거부 ────────────────────────────────────────────────────────────────
def test_rejected_records_code_and_releases_slot(env):
    clock, store, broker, mgr = env
    assert risk_guard.acquire_order_slot(store, "005930.KS", "buy", 30)
    broker.inject("reject")
    o = _submit(mgr)
    assert o.status == O.REJECTED and o.reject_code == "APBK0000" and "거부" in o.message
    assert any(a["kind"] == "order_rejected" for a in mgr.notifier.sent)
    # 거부는 submit 쪽(cycle)이 슬롯을 돌려준다. confirm 경로로 늦게 거부되면 OrderManager 가 돌려준다:
    o2 = mgr.book.transition(_submit(mgr, symbol="000660.KS", price=180_000), O.CANCELLED)
    assert o2.status == O.CANCELLED


def test_insufficient_cash_rejected_by_broker(env):
    _, _, _, mgr = env
    o = _submit(mgr, qty=1_000, price=71_100)
    assert o.status == O.REJECTED and o.reject_code == "APBK0952"


# ── 타임아웃: 실제로는 접수됨 → 다음 회차에 대조 복구 (완료 기준) ────────
def test_timeout_but_accepted_is_recovered_on_next_confirm(env):
    clock, store, broker, mgr = env
    broker.fill_policy = "never"
    broker.inject("timeout_accept")
    o = _submit(mgr)
    assert o.status == O.UNKNOWN and o.kis_order_no is None
    assert any(a["kind"] == "order_unknown" for a in mgr.notifier.sent)
    clock.advance(minutes=2)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.ACCEPTED, o.message
    assert o.kis_order_no == broker.state["orders"][0]["order_no"] and o.lookup == "daily_list"
    assert sm["recovered"] == 1 and sm["lost"] == 0
    broker.fill_policy = "immediate"
    clock.advance(minutes=2)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.FILLED


def test_timeout_and_filled_is_recovered_directly_to_filled(env):
    clock, _, broker, mgr = env
    broker.inject("timeout_accept")
    o = _submit(mgr)
    clock.advance(minutes=1)
    mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.FILLED and o.kis_order_no and o.fill_source == "broker"


def test_timeout_not_accepted_becomes_lost_after_10_minutes(env):
    clock, store, broker, mgr = env
    broker.inject("timeout_drop")
    o = _submit(mgr)
    assert o.status == O.UNKNOWN
    clock.advance(minutes=5)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.UNKNOWN  # 아직 10분 전
    clock.advance(minutes=6)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.LOST and sm["lost"] == 1
    assert any(a["kind"] == "order_lost" for a in mgr.notifier.sent)
    assert [e for e in store.events() if e["kind"] == "alert" and e["detail"]["kind"] == "order_lost"]


def test_two_matching_candidates_are_not_matched_and_alerted(env):
    """같은 종목·방향·수량 주문이 당일 목록에 2건 → 자동 매칭하지 않고 UNKNOWN 유지 + 알림(F-O3, S4)."""
    clock, store, broker, mgr = env
    broker.fill_policy = "never"
    broker.place_order("005930.KS", "buy", 10, 71_000)  # 사용자가 HTS 로 낸 같은 조건 주문
    broker.inject("timeout_accept")
    o = _submit(mgr)
    clock.advance(minutes=1)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.UNKNOWN and o.kis_order_no is None and o.lookup == "ambiguous_daily_list"
    assert sm["ambiguous"] == 1
    alerts = [a for a in mgr.notifier.sent if a["kind"] == "order_ambiguous"]
    assert len(alerts) == 1 and len(alerts[0]["candidates"]) == 2
    clock.advance(minutes=1)
    mgr.confirm()
    assert len([a for a in mgr.notifier.sent if a["kind"] == "order_ambiguous"]) == 1  # 알림은 한 번


def test_match_ignores_orders_outside_time_window_and_claimed(env):
    clock, _, broker, mgr = env
    broker.fill_policy = "never"
    first = _submit(mgr)  # 정상 접수(주문번호 있음) — 같은 조건이라도 이미 소유한 주문번호는 후보에서 뺀다
    assert first.status == O.ACCEPTED
    clock.advance(minutes=1)
    broker.inject("timeout_accept")
    second = _submit(mgr)
    clock.advance(minutes=1)
    mgr.confirm()
    second = mgr.book.get(second.id)
    assert second.status == O.ACCEPTED and second.kis_order_no != first.kis_order_no


def test_pending_left_behind_is_treated_as_unknown(env):
    clock, _, broker, mgr = env
    o = mgr.book.create_pending(
        symbol="005930.KS",
        name="삼성전자",
        side="buy",
        qty=1,
        limit_price=71_100,
        ref_price=71_000,
        signal_price=None,
        holdings_before=0,
        cycle_id=None,
        now=clock(),
    )
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.PENDING  # 유예 시간 안: 전송 중일 수 있다
    clock.advance(seconds=40)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.UNKNOWN
    clock.advance(minutes=11)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.LOST


# ── 빈 체결 목록(KIS 모의투자) → 보유수량 추정 (F-O6) ────────────────────
def test_empty_fill_list_infers_fill_from_holdings(env):
    clock, _, broker, mgr = env
    broker.hide_fills = True
    o = _submit(mgr, before=0)
    clock.advance(minutes=2)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.FILLED and o.fill_source == "inferred" and o.lookup == "holdings_inference"
    assert o.avg_fill_price == pytest.approx(71_100) and sm["inferred"] == 1


def test_empty_fill_list_partial_then_full(env):
    clock, _, broker, mgr = env
    broker.hide_fills = True
    broker.fill_policy = "partial"
    o = _submit(mgr, qty=10, before=0)
    clock.advance(minutes=2)
    mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.PARTIALLY_FILLED and o.filled_qty == 5 and o.fill_source == "inferred"
    clock.advance(minutes=2)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.FILLED


def test_inference_buy_avg_price_from_balance_change(env):
    clock, _, broker, mgr = env
    first = _submit(mgr, qty=10, price=70_000)
    clock.advance(minutes=1)
    mgr.confirm()
    assert mgr.book.get(first.id).status == O.FILLED
    broker.hide_fills = True
    acct = mgr.account()
    o = mgr.submit(
        symbol="005930.KS",
        name="삼성전자",
        side="buy",
        qty=10,
        limit_price=72_000,
        ref_price=72_000,
        signal_price=None,
        holdings_before=acct.qty("005930.KS"),
        avg_before=acct.holdings["005930"]["avg_price"],
        cycle_id=None,
    )
    clock.advance(minutes=1)
    mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.FILLED and o.avg_fill_price == pytest.approx(72_000, abs=1)


def test_inference_refused_when_other_open_order_on_same_symbol(env):
    clock, _, broker, mgr = env
    broker.hide_fills = True
    broker.fill_policy = "never"
    a = _submit(mgr, qty=5)
    b = _submit(mgr, qty=3)
    broker.fill_policy = "immediate"
    clock.advance(minutes=1)
    mgr.confirm()
    a, b = mgr.book.get(a.id), mgr.book.get(b.id)
    assert a.status == b.status == O.ACCEPTED  # 어느 주문이 체결됐는지 나눌 수 없음
    assert a.lookup == b.lookup == "ambiguous_open_orders"


def test_unknown_in_paper_with_empty_list_recovered_by_inference(env):
    clock, _, broker, mgr = env
    broker.hide_fills = True
    broker.inject("timeout_accept")
    o = _submit(mgr)
    clock.advance(minutes=1)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.FILLED and o.fill_source == "inferred" and sm["recovered"] == 1 and sm["lost"] == 0


# ── 미체결 자동 취소·소멸 ───────────────────────────────────────────────
def test_open_order_cancelled_after_30_minutes_and_slot_released(env):
    clock, store, broker, mgr = env
    broker.fill_policy = "never"
    assert risk_guard.acquire_order_slot(store, "005930.KS", "buy", 30)
    o = _submit(mgr)
    clock.advance(minutes=29)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.ACCEPTED
    clock.advance(minutes=2)
    sm = mgr.confirm()
    assert mgr.book.get(o.id).status == O.CANCEL_REQUESTED and sm["cancel_requested"] == 1
    assert ("cancel_order", o.kis_order_no) in broker.calls
    clock.advance(minutes=2)
    mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.CANCELLED and o.filled_qty == 0
    assert "005930.KS:buy" not in store.risk.get("slots", {})  # 미체결 → 쿨다운 슬롯 반환(F-R3)


@pytest.mark.parametrize("hide", [False, True], ids=["broker-reports-cancel", "no-list-expire"])
def test_previous_day_open_order_expires(env, hide):
    clock, _, broker, mgr = env
    broker.fill_policy = "never"
    broker.hide_fills = hide
    mgr.cfg = OrderConfig(cancel_open_after_min=0)  # 자동 취소 끔 → 소멸 경로 확인
    o = _submit(mgr)
    clock.advance(days=1)
    sm = mgr.confirm()
    o = mgr.book.get(o.id)
    assert o.status == O.CANCELLED and o.filled_qty == 0
    if hide:  # 목록에 근거가 없으면 KRX 당일 주문 규칙으로 소멸 처리
        assert "소멸" in o.message and sm["expired"] == 1
    else:  # 전날 목록이 취소를 보여 주면 그대로 반영
        assert o.lookup == "daily_list"


# ── 회차 규칙: 당일 목록 1회, 소프트 데드라인, 오래된 순 순환 ───────────
def test_daily_list_fetched_once_per_round(env):
    clock, _, broker, mgr = env
    broker.fill_policy = "never"
    for sym, px in (("005930.KS", 71_100), ("000660.KS", 180_000), ("042700.KS", 100_000)):
        broker.inject("timeout_accept")
        _submit(mgr, symbol=sym, price=px, qty=1)
    broker.calls.clear()
    clock.advance(minutes=1)
    mgr.confirm()
    assert sum(1 for c in broker.calls if c[0] == "today_orders") == 1


def test_soft_deadline_defers_and_rotates(env):
    clock, _, broker, mgr = env
    broker.fill_policy = "never"
    ids = [_submit(mgr, symbol=s, price=p, qty=1).id for s, p in (("005930.KS", 71_100), ("000660.KS", 180_000))]
    ticks = iter([0.0, 0.0, 999.0, 999.0, 999.0])  # 시작, 1건 확인 후 예산 초과
    mgr.monotonic = lambda: next(ticks)
    sm = mgr.confirm(deadline_sec=10)
    assert sm["checked"] == 1 and sm["deferred"] == 1
    first_checked = [o for o in mgr.book.list() if o.last_checked_at]
    assert [o.id for o in first_checked] == [ids[0]]
    mgr.monotonic = lambda: 0.0
    order = [o.id for o in mgr.book.open_orders()]
    assert order[0] == ids[1]  # 확인 안 된 주문이 다음 회차 맨 앞


# ── 봇 소유 범위·예약 (F-O8, F-R3) ─────────────────────────────────────
def test_bot_scope_excludes_user_holdings_and_reserves_lost_sells(env):
    clock, store, broker, mgr = env
    broker.place_order("000660.KS", "buy", 7, 180_000)  # 사용자가 직접 산 종목
    o = _submit(mgr, qty=10)
    clock.advance(minutes=1)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.FILLED
    broker.place_order("005930.KS", "buy", 5, 71_100)  # 사용자가 같은 종목을 더 삼
    clock.advance(seconds=5)
    acct = mgr.account()
    pos = mgr.bot_positions(acct)
    assert set(pos) == {"005930.KS"} and pos["005930.KS"]["quantity"] == 10 and pos["005930.KS"]["broker_qty"] == 15
    assert mgr.sellable("000660.KS", 7, acct)[0] == 0  # 봇이 산 적 없는 종목은 못 판다
    qty, note = mgr.sellable("005930.KS", 15, acct)
    assert qty == 10 and "봇 소유 10주" in note
    # LOST 매도는 예약으로 남는다
    broker.inject("timeout_drop")
    lost = _submit(mgr, side="sell", qty=4, price=71_000, before=15)
    clock.advance(minutes=11)
    mgr.confirm()
    assert mgr.book.get(lost.id).status == O.LOST
    assert mgr.sell_reserved("005930.KS") == 4
    assert mgr.sellable("005930.KS", 10, mgr.account())[0] == 6
    rec = mgr.reconcile(mgr.account())
    assert rec["mismatch_count"] == 0 and {x["symbol"] for x in rec["outside_bot"]} == {"000660.KS", "005930.KS"}


def test_open_buy_exposure_counts_remaining(env):
    clock, _, broker, mgr = env
    broker.fill_policy = "partial"
    o = _submit(mgr, qty=10, price=71_100)
    assert mgr.open_buy_exposure() == {"005930.KS": pytest.approx(711_000)}
    clock.advance(minutes=1)
    mgr.confirm()
    assert mgr.book.get(o.id).filled_qty == 5
    assert mgr.open_buy_exposure() == {"005930.KS": pytest.approx(355_500)}


def test_reconcile_detects_ledger_above_balance(env):
    clock, _, broker, mgr = env
    o = _submit(mgr, qty=10)
    clock.advance(minutes=1)
    mgr.confirm()
    assert mgr.book.get(o.id).status == O.FILLED
    broker.state["holdings"]["005930"]["quantity"] = 6  # 장부(봇 10주)와 잔고(6주)가 어긋남
    rec = mgr.reconcile(mgr.account())
    assert rec["mismatch_count"] == 1 and rec["mismatch"][0] == {"symbol": "005930.KS", "bot_qty": 10, "broker_qty": 6}
