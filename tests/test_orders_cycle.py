"""live 사이클·run-day·비상정지 (PRD F-O7·F-O8·F-R3·F-R5·F-C2·F-C4, 작업 6~11) — MockBroker·가짜 시계, 네트워크 없음."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

import pytest
from _live import CAL, CANDLES, SEMIS, Clock, FakeMarket, kst, live_cycle

from qts.broker import orders as O
from qts.broker.mock import MockBroker
from qts.broker.settings import OrderConfig
from qts.calendar import market_state
from qts.cli import main
from qts.engine.execution import OrderManager
from qts.engine.halt import emergency_halt, resume
from qts.engine.run_day import RunDay
from qts.store import Store

FRI_0900 = kst(2026, 12, 4, 9, 0, 30)


# ── 한 사이클(live) ─────────────────────────────────────────────────────
def test_live_cycle_submits_through_order_layer_not_virtual_ledger(tmp_path):
    clock = Clock(FRI_0900)
    cyc = live_cycle(tmp_path, clock)
    log = cyc.run_cycle()
    assert log["mode"] == "mock" and log["data"]["asof"] == "2026-12-03"  # 신호 = 직전 거래일 종가
    rows = cyc.orders.book.list()
    assert len(rows) == 3 and all(o.status == O.ACCEPTED for o in rows)
    assert log["orders"] == [o.client_order_id for o in rows]
    assert cyc.store.positions() == {}  # live 는 가상 장부를 쓰지 않는다(F-O7)
    for o in rows:
        last_close = CANDLES[o.symbol][-1]["close"]
        assert o.ref_price == pytest.approx(last_close)  # 주문 직전 현재가 재조회(F-D4)
        assert o.limit_price > o.ref_price  # 매수 +1틱
        assert o.signal_price == pytest.approx(last_close)
    # 다음 사이클 시작 때 체결 확인 → 봇 소유 보유로 잡힌다
    clock.advance(minutes=31)
    log2 = cyc.run_cycle()
    assert log2["confirm"]["filled"] == 3
    st = cyc.last_stages["state"]
    assert set(st.positions) == set(SEMIS)
    assert log2["account"]["source"] == "broker"


def test_signal_ignores_todays_partial_bar(tmp_path):
    clock = Clock(FRI_0900)
    market = FakeMarket()
    for sym in market.candles:  # 장중 미완성 봉(오늘 09:00)이 섞여 있어도 쓰지 않는다
        last = dict(market.candles[sym][-1])
        last.update(time=int(clock().timestamp()), close=last["close"] * 3)
        market.candles[sym].append(last)
    cyc = live_cycle(tmp_path, clock, market=market)
    cyc.run_cycle(dry_run=True)
    snap = cyc.last_stages["snap"]
    assert snap.prices[SEMIS[0]] == pytest.approx(CANDLES[SEMIS[0]][-1]["close"])


def test_stale_close_blocks_orders(tmp_path):
    clock = Clock(FRI_0900)
    market = FakeMarket({k: v[:-1] for k, v in CANDLES.items()})  # 12-03 봉 없음
    cyc = live_cycle(tmp_path, clock, market=market)
    log = cyc.run_cycle()
    assert log["skip_reason"] == "data_not_ready" and log["orders"] == []
    assert cyc.orders.book.list() == [] and "종가 미확정" in log["errors"][-1]


@pytest.mark.parametrize(
    ("when", "state"),
    [
        (kst(2026, 12, 4, 8, 30), "pre_open"),
        (kst(2026, 12, 4, 15, 35), "after_close"),
    ],
)
def test_outside_market_hours_skips_submit_and_releases_slots(tmp_path, when, state):
    clock = Clock(when)
    cyc = live_cycle(tmp_path, clock)
    log = cyc.run_cycle()
    assert market_state(when, CAL)[0] == state
    assert cyc.orders.book.list() == [] and not [c for c in cyc.broker.calls if c[0] == "place_order"]
    codes = {x["reason"] for x in log["risk"]["skipped"]}
    assert codes == {f"market_{state}"}
    assert cyc.store.risk.get("slots") == {}  # 쿨다운 슬롯 반환(F-R3)


def test_balance_error_holds_all_orders(tmp_path):
    clock = Clock(FRI_0900)
    broker = MockBroker(10_000_000, clock=clock)
    broker.inject("balance_error")
    cyc = live_cycle(tmp_path, clock, broker=broker)
    log = cyc.run_cycle()
    assert log["skip_reason"] == "balance_unavailable" and "잔고 확인 실패" in log["note"]
    assert not [c for c in broker.calls if c[0] == "place_order"]


def test_balance_validation_failure_holds_orders(tmp_path):
    clock = Clock(FRI_0900)

    class ZeroEval(MockBroker):
        def balance(self):
            return {"cash": 0.0, "total_eval": 0.0, "holdings": [], "environment": "mock"}

    cyc = live_cycle(tmp_path, clock, broker=ZeroEval(10_000_000, clock=clock))
    log = cyc.run_cycle()
    assert log["skip_reason"] == "balance_unavailable" and "평가액" in log["note"]


def test_risk_store_unavailable_blocks_orders(tmp_path, monkeypatch):
    clock = Clock(FRI_0900)
    cyc = live_cycle(tmp_path, clock)

    def broken_save():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cyc.store, "save", broken_save)
    log = cyc.run_cycle()
    assert {x["reason"] for x in log["risk"]["skipped"]} == {"risk_store_unavailable"}
    assert not [c for c in cyc.broker.calls if c[0] == "place_order"]


def test_sector_cap_includes_open_buys(tmp_path):
    clock = Clock(FRI_0900)
    cyc = live_cycle(tmp_path, clock, risk_sector_cap_pct=15.0, risk_max_position_pct=30.0)
    log = cyc.run_cycle()
    skipped = [x for x in log["risk"]["skipped"] if x["reason"] == "sector_cap"]
    assert skipped and "반도체" in skipped[0]["detail"]
    total = sum(o.qty * o.limit_price for o in cyc.orders.book.list())
    assert total <= 10_000_000 * 0.15 * 1.01  # 호가 +1틱 여유
    # 다음 사이클: 체결 전 미체결 매수도 섹터 비중에 들어간다
    cyc.broker.fill_policy = "never"
    clock.advance(minutes=31)
    log2 = cyc.run_cycle()
    assert not log2["orders"]


def test_requote_failure_and_big_move_skip(tmp_path):
    clock = Clock(FRI_0900)
    market = FakeMarket()
    market.fail_quotes.add(SEMIS[0])
    market.quotes[SEMIS[1]] = CANDLES[SEMIS[1]][-1]["close"] * 1.2  # 20% 급변
    cyc = live_cycle(tmp_path, clock, market=market)
    log = cyc.run_cycle()
    codes = {x["symbol"]: x["reason"] for x in log["risk"]["skipped"]}
    assert codes == {SEMIS[0]: "requote_failed", SEMIS[1]: "price_moved"}
    assert [o.symbol for o in cyc.orders.book.list()] == [SEMIS[2]]


def test_live_sell_only_bot_owned_quantity(tmp_path):
    clock = Clock(FRI_0900)
    cyc = live_cycle(tmp_path, clock)
    cyc.run_cycle()
    clock.advance(minutes=1)
    cyc.orders.confirm()
    cyc.broker.place_order(SEMIS[0], "buy", 3, cyc.orders.book.list()[0].limit_price)  # 사용자 직접 매수 3주
    bot_qty = cyc.orders.bot_quantities()[SEMIS[0]]
    # 다음 날 모든 종목 매도 판단
    clock.advance(days=3)  # 월요일 12-07, 신호 기준일 12-04 → 그 봉을 붙인다
    for sym in cyc.market.candles:
        last = dict(cyc.market.candles[sym][-1])
        last["time"] += 86_400
        cyc.market.candles[sym].append(last)
    cyc.settings = replace(cyc.settings, custom_buy_score=99, custom_sell_score=99)
    cyc.run_cycle()
    sells = [o for o in cyc.orders.book.list(side="sell")]
    assert {o.symbol for o in sells} == set(SEMIS)
    s0 = next(o for o in sells if o.symbol == SEMIS[0])
    assert s0.qty <= bot_qty  # 사용자분 3주는 팔지 않는다
    assert s0.limit_price < s0.ref_price  # 매도 −1틱


def test_same_day_duplicate_order_blocked_even_after_cooldown(tmp_path):
    clock = Clock(FRI_0900)
    cyc = live_cycle(tmp_path, clock, risk_cooldown_min=1)
    cyc.broker.fill_policy = "never"
    cyc.run_cycle()
    assert len(cyc.orders.book.list()) == 3
    clock.advance(minutes=5)  # 쿨다운은 지났지만 미체결 매수가 열려 있다
    log = cyc.run_cycle()
    assert not log["orders"] and len(cyc.orders.book.list()) == 3
    assert {x["reason"] for x in log["risk"]["skipped"]} == {"already_ordered_today"}
    # 체결된 뒤에도 같은 날 같은 방향은 다시 내지 않는다
    cyc.broker.fill_policy = "immediate"
    clock.advance(minutes=5)
    cyc.orders.confirm()
    clock.advance(minutes=5)
    assert not cyc.run_cycle()["orders"]


# ── run-day ────────────────────────────────────────────────────────────
def test_run_day_full_cycle_mock(tmp_path):
    clock = Clock(kst(2026, 12, 4, 8, 50))
    cyc = live_cycle(tmp_path, clock)
    rd = RunDay(cyc, clock=clock, sleep=clock.sleep, reports_dir=tmp_path / "reports")
    res = rd.run()
    assert res["status"] == "ok" and len(res["orders"]) == 3
    assert res["lost"] == 0 and res["reconcile"]["mismatch_count"] == 0
    rows = cyc.orders.book.list()
    assert all(o.status == O.FILLED for o in rows)
    assert all(datetime_kst(o.created_at) >= "09:00" for o in rows)
    assert clock() >= kst(2026, 12, 4, 15, 40)  # 15:40 리포트까지 돈다
    report = (tmp_path / "reports" / "daily-2026-12-04.md").read_text(encoding="utf-8")
    assert "불일치 0건" in report and "LOST 0" in report
    snaps = cyc.store.snapshots()
    assert snaps[-1]["date"] == "2026-12-04" and snaps[-1]["risk"]["reconcile"]["mismatch_count"] == 0
    assert [e for e in cyc.store.events() if e["kind"] == "run_day"]


def datetime_kst(iso: str) -> str:
    from datetime import datetime

    from qts.calendar import KST

    return datetime.fromisoformat(iso).astimezone(KST).strftime("%H:%M")


def test_run_day_unfilled_orders_cancelled_after_30_minutes(tmp_path):
    clock = Clock(kst(2026, 12, 4, 8, 59))
    broker = MockBroker(10_000_000, clock=clock, fill_policy="never")
    cyc = live_cycle(tmp_path, clock, broker=broker)
    res = RunDay(cyc, clock=clock, sleep=clock.sleep, reports_dir=tmp_path / "r").run()
    rows = cyc.orders.book.list()
    assert rows and all(o.status == O.CANCELLED and o.filled_qty == 0 for o in rows)
    assert res["reconcile"]["mismatch_count"] == 0 and cyc.store.risk.get("slots") == {}


def test_run_day_paper_like_empty_fill_list(tmp_path):
    clock = Clock(kst(2026, 12, 4, 8, 59))
    broker = MockBroker(10_000_000, clock=clock, hide_fills=True)
    cyc = live_cycle(tmp_path, clock, broker=broker)
    res = RunDay(cyc, clock=clock, sleep=clock.sleep, reports_dir=tmp_path / "r").run()
    rows = cyc.orders.book.list()
    assert all(o.status == O.FILLED and o.fill_source == "inferred" for o in rows)
    assert res["reconcile"]["mismatch_count"] == 0 and res["lost"] == 0


def test_run_day_skips_holiday_and_late_open(tmp_path):
    clock = Clock(kst(2026, 12, 25, 8, 50))
    cyc = live_cycle(tmp_path, clock)
    res = RunDay(cyc, clock=clock, sleep=clock.sleep).run()
    assert res["status"] == "skipped" and "성탄절" in res["reason"]
    assert not cyc.broker.calls
    # 수능일(2026-11-19)은 10:00 개장 — 주문은 10시 이후
    clock2 = Clock(kst(2026, 11, 19, 8, 50))
    market = FakeMarket(
        {k: [c for c in v if c["time"] < kst(2026, 11, 19, 0, 0).timestamp()] for k, v in CANDLES.items()}
    )
    cyc2 = live_cycle(tmp_path / "b", clock2, market=market)
    RunDay(cyc2, clock=clock2, sleep=clock2.sleep, reports_dir=tmp_path / "b" / "r").run()
    assert all(datetime_kst(o.created_at) >= "10:00" for o in cyc2.orders.book.list())
    assert cyc2.orders.book.list()


def test_run_day_requires_live(tmp_path):
    from _live import live_settings

    from qts.engine.cycle import Cycle

    s = live_settings(tmp_path, mode="paper")
    with pytest.raises(ValueError, match="live"):
        RunDay(Cycle(s, store=Store(tmp_path / "p.db", "u", 1e7), market=FakeMarket(), broker=None))


# ── 비상정지 (F-C4) ─────────────────────────────────────────────────────
def _open_orders(tmp_path, clock):
    store = Store(tmp_path / "k.db", "u", 10_000_000)
    broker = MockBroker(10_000_000, clock=clock, fill_policy="never")
    mgr = OrderManager(store, broker, OrderConfig.load(), clock=clock)
    for sym, px in (("005930.KS", 71_100), ("000660.KS", 180_000), ("042700.KS", 100_000)):
        mgr.submit(
            symbol=sym, name=sym, side="buy", qty=1, limit_price=px, ref_price=px, signal_price=px,
            holdings_before=0, cycle_id=None,
        )  # fmt: skip
    broker.inject("timeout_drop")
    mgr.submit(
        symbol="035420.KS", name="NAVER", side="buy", qty=1, limit_price=200_000, ref_price=200_000,
        signal_price=None, holdings_before=0, cycle_id=None,
    )  # fmt: skip
    return store, broker, mgr


def test_kill_requests_cancel_for_every_open_order_even_if_some_fail(tmp_path):
    clock = Clock(FRI_0900)
    store, broker, mgr = _open_orders(tmp_path, clock)
    with_no = [o for o in mgr.book.list(O.OPEN) if o.kis_order_no]
    assert len(with_no) == 3
    broker.inject("cancel_fail")  # 첫 취소 실패
    summary = emergency_halt(store, mgr, "테스트 정지", source="test")
    called = [c[1] for c in broker.calls if c[0] == "cancel_order"]
    assert sorted(called) == sorted(o.kis_order_no for o in with_no)  # 100% 호출
    c = summary["cancel"]
    assert (c["requested"], c["failed"], c["unresolved"]) == (2, 1, 1)
    assert store.risk["kill_switch"] is True and store.risk["auto_enabled"] is False
    assert store.risk["halt_reason"] == "테스트 정지"
    kinds = [e["kind"] for e in store.events()]
    assert "halt" in kinds and "alert" in kinds
    halt_ev = next(e for e in store.events() if e["kind"] == "halt")
    assert halt_ev["detail"]["cancel"]["requested"] == 2
    statuses = sorted(o.status for o in mgr.book.list())
    assert statuses.count(O.CANCEL_REQUESTED) == 2 and statuses.count(O.ACCEPTED) == 1


def test_kill_still_cancels_when_risk_store_write_fails(tmp_path, monkeypatch):
    clock = Clock(FRI_0900)
    store, broker, mgr = _open_orders(tmp_path, clock)

    def broken():
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(store, "save", broken)
    summary = emergency_halt(store, mgr, "저장 실패 중 정지")
    assert summary["errors"] and summary["cancel"]["requested"] == 3
    assert len([c for c in broker.calls if c[0] == "cancel_order"]) == 3


def test_kill_resolves_unknown_order_by_daily_list_then_cancels(tmp_path):
    clock = Clock(FRI_0900)
    store = Store(tmp_path / "k2.db", "u", 10_000_000)
    broker = MockBroker(10_000_000, clock=clock, fill_policy="never")
    mgr = OrderManager(store, broker, OrderConfig.load(), clock=clock)
    broker.inject("timeout_accept")
    o = mgr.submit(
        symbol="005930.KS", name="삼성전자", side="buy", qty=1, limit_price=71_100, ref_price=71_100,
        signal_price=None, holdings_before=0, cycle_id=None,
    )  # fmt: skip
    assert o.status == O.UNKNOWN
    summary = emergency_halt(store, mgr, "정지")
    assert summary["cancel"]["requested"] == 1 and summary["cancel"]["unresolved"] == 0
    assert mgr.book.get(o.id).status == O.CANCEL_REQUESTED


def test_halted_cycle_does_nothing_and_resume_needs_reason(tmp_path):
    clock = Clock(FRI_0900)
    cyc = live_cycle(tmp_path, clock)
    emergency_halt(cyc.store, cyc.orders, "점검")
    log = cyc.run_cycle()
    assert log["risk"]["halt"] is True and log["orders"] == [] and not cyc.broker.calls
    with pytest.raises(ValueError):
        resume(cyc.store, "  ")
    resume(cyc.store, "점검 끝")
    assert cyc.store.risk["kill_switch"] is False and cyc.store.risk["auto_enabled"] is True
    assert cyc.store.events()[-1] == {**cyc.store.events()[-1], "kind": "resume"}
    assert cyc.run_cycle()["orders"]


def test_daily_loss_halt_in_live_cancels_open_orders(tmp_path):
    clock = Clock(FRI_0900)
    broker = MockBroker(10_000_000, clock=clock, fill_policy="never")
    cyc = live_cycle(tmp_path, clock, broker=broker)
    cyc.run_cycle()
    open_rows = cyc.orders.book.list(O.OPEN)
    assert open_rows
    broker.state["cash"] -= 500_000  # 계좌 평가액 −5% (일손실 한도 3%)
    clock.advance(minutes=5)
    log = cyc.run_cycle()
    assert log["risk"]["halt"] is True
    assert cyc.store.risk["kill_switch"] is True
    assert {c[1] for c in broker.calls if c[0] == "cancel_order"} == {o.kis_order_no for o in open_rows}


def test_cli_kill_and_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    assert main(["kill", "--mode", "live", "--broker", "mock", "--reason", "수동 점검"]) == 0
    out = capsys.readouterr().out
    assert "비상 정지 ON — 수동 점검" in out
    assert main(["resume"]) == 2
    assert main(["resume", "--reason", "점검 완료"]) == 0
    store = Store(tmp_path / "qts.db", "local", 10_000_000)
    assert [e["kind"] for e in store.events() if e["kind"] in ("halt", "resume")] == ["halt", "resume"]
    capsys.readouterr()
    assert main(["orders", "--json", "--open"]) == 0
    assert json.loads(capsys.readouterr().out) == []
