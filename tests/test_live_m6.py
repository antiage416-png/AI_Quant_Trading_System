"""M6 실전 전환 준비 — 한도·3중 확인·사전 점검·괴리·진입 조건. MockBroker 만 쓰고 네트워크는 없다."""

from __future__ import annotations

import json
import socket
import urllib.request
from dataclasses import replace
from datetime import UTC, datetime

import conftest
import pytest
from _live import CAL, SEMIS, Clock, FakeMarket, kst, live_cycle, live_settings

from qts.broker import orders as O
from qts.broker.base import OrderRejected
from qts.broker.kis import KISClient
from qts.broker.mock import MockBroker
from qts.broker.real_guard import REAL_TRADING_UNLOCKED, LiveOrderBlocked
from qts.broker.settings import OrderConfig
from qts.calendar import load_calendar
from qts.cli import main
from qts.config import Settings
from qts.data.panel import mock_panel
from qts.engine import cycle as C
from qts.engine.execution import OrderManager
from qts.engine.halt import emergency_halt, resume
from qts.live import activation, readiness
from qts.live.drift import build_drift, to_markdown, write_drift
from qts.live.guard import LiveGuard
from qts.live.limits import LiveConfigError, LiveLimits, load_limits, sync_limits
from qts.live.preflight import run_preflight
from qts.store import Store
from qts.strategy.spec import StrategySpec, draft_path, load_spec

FRI_0900 = kst(2026, 12, 4, 9, 0, 30)
ACCOUNT = "1234567801"
ENV = {activation.CONFIRM_ENV: activation.CONFIRM_VALUE}
REAL = {
    "mode": "live",
    "broker": "auto",
    "kis_paper": False,
    "kis_real_enabled": True,
    "kis_app_key": "k",
    "kis_app_secret": "s",
    "kis_account_no": ACCOUNT,
    "strategy_id": "ma-cross-basic",
}


def placed(broker) -> list:
    return [c for c in broker.calls if c[0] == "place_order"]


def live_json(tmp_path, **limits):
    base = {"max_order_krw": 500_000, "max_daily_krw": 2_000_000, "max_orders_per_day": 5, "max_positions": 3}
    path = tmp_path / "live.json"
    path.write_text(
        json.dumps(
            {
                "limits": base | limits,
                "preflight": {"min_free_mb": 0, "max_clock_skew_sec": 5, "ntp_servers": []},
                "readiness": {"min_days": 20},
            }
        ),
        encoding="utf-8",
    )
    return path


def _real_cycle(tmp_path, clock, broker, budget):
    s = live_settings(tmp_path, **(REAL | {"per_trade_budget": budget}))
    store = Store(tmp_path / "live.db", s.user_id, s.initial_capital)
    cyc = C.Cycle(s, store=store, market=FakeMarket(), broker=broker, calendar=CAL, clock=clock)
    cyc.orders.monotonic = lambda: 0.0
    return cyc


@pytest.fixture
def real(tmp_path, monkeypatch):
    """environment=real 로 보이는 MockBroker 사이클(활성화까지 끝난 상태). 한도는 kw 로 바꾼다."""
    monkeypatch.setenv(activation.CONFIRM_ENV, activation.CONFIRM_VALUE)

    def make(*, enable=True, offset=0.0, budget=400_000.0, **limits):
        clock = Clock(FRI_0900)
        broker = MockBroker(10_000_000, clock=clock, fill_policy="never")
        broker.environment = "real"
        cyc = _real_cycle(tmp_path, clock, broker, budget)
        cyc.orders.live_guard = LiveGuard(
            cyc.settings,
            cyc.store,
            config_path=live_json(tmp_path, **limits),
            clock_offset=lambda servers: offset,
            signal_mode="spec",  # 사이클은 custom(모두 매수)으로 주문을 만들고, 점검은 spec 기준으로 본다
        )
        if enable:
            assert activation.enable(cyc.settings, cyc.store, "5678", ready=True) == []
        return cyc

    return make


# ── 실전 주문이 나가지 않아야 하는 경우(브로커 호출 0회) ────────────────
def test_control_all_checks_pass_then_orders_are_submitted(real):
    cyc = real()
    log = cyc.run_cycle()
    assert log["mode"] == "kis_live" and len(placed(cyc.broker)) == 3 and len(log["orders"]) == 3


@pytest.mark.parametrize(
    ("kw", "code"),
    [
        ({"budget": 1_000_000.0, "max_order_krw": 100_000}, "live_max_order"),
        ({"max_daily_krw": 1}, "live_max_daily"),
    ],
)
def test_over_limit_is_rejected_before_submit(real, kw, code):
    cyc = real(**kw)
    log = cyc.run_cycle()
    assert placed(cyc.broker) == [] and cyc.orders.book.list() == []
    assert {x["reason"] for x in log["risk"]["skipped"]} == {code}
    alerts = [e["detail"] for e in cyc.store.events() if e["kind"] == "alert"]
    assert any(a["kind"] == "live_order_blocked" and a["code"] == code for a in alerts)
    assert cyc.store.risk["slots"] == {}


def test_order_count_and_position_limits(real):
    cyc = real(max_orders_per_day=1)
    log = cyc.run_cycle()
    assert len(placed(cyc.broker)) == 1
    assert {x["reason"] for x in log["risk"]["skipped"]} == {"live_max_orders"}


def test_position_limit_counts_open_buys(real):
    cyc = real(max_positions=2)
    log = cyc.run_cycle()
    assert len(placed(cyc.broker)) == 2
    assert {x["reason"] for x in log["risk"]["skipped"]} == {"live_max_positions"}


def _submit(mgr, symbol=SEMIS[0], side="buy", qty=1, price=100_000):
    return mgr.submit(
        symbol=symbol,
        name="x",
        side=side,
        qty=qty,
        limit_price=price,
        ref_price=price,
        signal_price=price,
        holdings_before=0,
        cycle_id="c",
    )


def test_daily_total_continues_across_cycles(real):
    """M4 결함: 일 총액을 사이클마다 0 에서 다시 셌다."""
    cyc = real(max_daily_krw=250_000)
    for _ in range(2):
        assert cyc.orders.live_guard.begin(cyc.clock()) == []
        _submit(cyc.orders)
    assert cyc.orders.live_guard.begin(cyc.clock()) == []
    with pytest.raises(LiveOrderBlocked) as e:
        _submit(cyc.orders)
    assert e.value.code == "live_max_daily" and len(placed(cyc.broker)) == 2


def test_not_enabled_blocks_cycle(real):
    cyc = real(enable=False)
    log = cyc.run_cycle()
    assert placed(cyc.broker) == [] and log["skip_reason"] == "preflight_failed"
    assert any("live enable" in e for e in log["errors"])


def test_confirm_env_removed_after_enable_blocks(real, monkeypatch):
    cyc = real()
    monkeypatch.delenv(activation.CONFIRM_ENV)
    cyc.run_cycle()
    assert placed(cyc.broker) == []


def test_preflight_failure_blocks_cycle(real):
    cyc = real(offset=60.0)  # 시계 오차
    log = cyc.run_cycle()
    assert placed(cyc.broker) == [] and log["skip_reason"] == "preflight_failed"
    assert any("시계" in e for e in log["errors"])
    with pytest.raises(LiveOrderBlocked):  # 사이클을 거치지 않은 직접 제출도 막힌다
        _submit(cyc.orders)
    assert placed(cyc.broker) == []


def test_missing_guard_and_broken_limit_file_fail_closed(real, tmp_path):
    cyc = real()
    cyc.orders.live_guard.begin(cyc.clock())
    (tmp_path / "live.json").write_text("{}", encoding="utf-8")
    with pytest.raises(LiveOrderBlocked) as e:
        _submit(cyc.orders)
    assert e.value.code == "live_guard_error"
    with pytest.raises(LiveOrderBlocked):
        _submit(OrderManager(cyc.store, cyc.broker, OrderConfig.load(), clock=cyc.clock))
    assert placed(cyc.broker) == []


@pytest.mark.parametrize("how", ["kill", "disable"])
def test_kill_or_disable_from_another_process_stops_next_order(real, tmp_path, how):
    cyc = real()
    original = cyc.broker.place_order

    def first_then_stop(*a, **kw):
        other = Store(cyc.store.path, cyc.store.user_id, 10_000_000)
        emergency_halt(other, None, "다른 터미널") if how == "kill" else activation.disable(other)
        other.close()
        return original(*a, **kw)

    cyc.broker.place_order = first_then_stop
    log = cyc.run_cycle()
    assert len(placed(cyc.broker)) == 1
    assert {x["reason"] for x in log["risk"]["skipped"]} == {"halted" if how == "kill" else "live_inactive"}
    again = Store(cyc.store.path, cyc.store.user_id, 10_000_000)  # 실행 중이던 프로세스가 정지를 되돌리지 않는다
    assert again.risk["kill_switch"] is (how == "kill") and ("live" in again.risk) is (how == "kill")


def test_kill_during_paper_cycle_stops_next_order(tmp_path):
    """실전 문지기가 없는 모의투자에서도 다른 터미널의 kill 이 다음 주문부터 듣는다."""
    clock = Clock(FRI_0900)
    broker = MockBroker(10_000_000, clock=clock, fill_policy="never")
    cyc = live_cycle(tmp_path, clock, broker=broker)
    original = broker.place_order

    def first_then_kill(*a, **kw):
        emergency_halt(Store(cyc.store.path, cyc.store.user_id, 10_000_000), None, "다른 터미널")
        return original(*a, **kw)

    broker.place_order = first_then_kill
    log = cyc.run_cycle()
    assert len(placed(broker)) == 1 and {x["reason"] for x in log["risk"]["skipped"]} == {"halted"}


def test_risk_save_keeps_other_process_kill(tmp_path):
    a = Store(tmp_path / "a.db", "local", 1e7)
    a.risk["orders_count"] = {"x": 1}
    a.save()
    emergency_halt(Store(tmp_path / "a.db", "local", 1e7), None, "정지")
    a.risk["orders_count"] = {"x": 2}
    a.save()
    b = Store(tmp_path / "a.db", "local", 1e7)
    assert b.risk["kill_switch"] is True and b.risk["orders_count"] == {"x": 2}
    resume(b, "해제")
    a.refresh_risk()
    assert a.risk["kill_switch"] is False


# ── 전환 3중 확인 ───────────────────────────────────────────────────────
@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "qts.db", "local", 1e7) as s:
        yield s


@pytest.mark.parametrize(
    ("settings_kw", "environ", "last4", "ready", "ok"),
    [
        ({}, ENV, "5678", True, True),
        ({"kis_paper": True}, ENV, "5678", True, False),
        ({"mode": "paper"}, ENV, "5678", True, False),
        ({"kis_real_enabled": False}, ENV, "5678", True, False),
        ({}, {}, "5678", True, False),
        ({}, {activation.CONFIRM_ENV: "i-understand"}, "5678", True, False),
        ({}, ENV, "7801", True, False),  # 상품코드 포함 끝자리는 아님
        ({}, ENV, "", True, False),
        ({"kis_account_no": ""}, ENV, "", True, False),
        ({}, ENV, "5678", False, False),  # 진입 조건 미통과
    ],
)
def test_enable_needs_every_confirmation(store, settings_kw, environ, last4, ready, ok):
    s = Settings(**(REAL | settings_kw))
    failed = activation.enable(s, store, last4, ready=ready, environ=environ)
    assert (failed == []) is ok
    assert (activation.inactive_reason(s, store, environ) is None) is ok
    dump = json.dumps([store.risk, store.events()], ensure_ascii=False)
    assert ACCOUNT[:8] not in dump and "5678" not in json.dumps(store.events())


def test_account_change_deactivates_and_disable_is_immediate(store):
    s = Settings(**REAL)
    assert activation.enable(s, store, "5678", ready=True, environ=ENV) == []
    assert activation.inactive_reason(replace(s, kis_account_no="8765432101"), store, ENV)
    assert activation.disable(store) is True and activation.inactive_reason(s, store, ENV)
    assert activation.disable(store) is False


def test_cli_enable_fails_without_readiness_and_disable_never_asks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    for k, v in {
        "QUANT_MODE": "live",
        "KIS_PAPER": "false",
        "KIS_REAL_ENABLED": "true",
        "KIS_APP_KEY": "k",
        "KIS_APP_SECRET": "s",
        "KIS_ACCOUNT_NO": ACCOUNT,
        **ENV,
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr("builtins.input", lambda prompt="": "5678")
    assert main(["live", "enable"]) == 1
    assert "진입 조건" in capsys.readouterr().err

    def no_input(prompt=""):
        raise AssertionError("disable 은 묻지 않는다")

    monkeypatch.setattr("builtins.input", no_input)
    assert main(["live", "disable"]) == 0 and main(["live", "readiness"]) == 1 and main(["live", "status"]) == 0
    assert ACCOUNT[:8] not in capsys.readouterr().out


# ── 한도 설정 ───────────────────────────────────────────────────────────
def test_shipped_limits_are_defaults_and_raise_is_logged(store, tmp_path):
    assert load_limits() == LiveLimits(500_000, 2_000_000, 5, 3)
    assert sync_limits(store, load_limits()) == []
    assert not [e for e in store.events() if e["kind"] == "live_limits_changed"]
    up = load_limits(live_json(tmp_path, max_order_krw=600_000, max_positions=2))
    assert sync_limits(store, up) == ["max_order_krw"] and sync_limits(store, up) == []
    ev = [e["detail"] for e in store.events() if e["kind"] == "live_limits_changed"]
    assert len(ev) == 1 and ev[0]["before"]["max_order_krw"] == 500_000 and ev[0]["after"]["max_order_krw"] == 600_000


@pytest.mark.parametrize("bad", [0, -1, "500000", None, True, 1.5])
def test_invalid_limits_are_refused(tmp_path, bad):
    with pytest.raises(LiveConfigError):
        load_limits(live_json(tmp_path, max_order_krw=bad))
    with pytest.raises(LiveConfigError):
        load_limits(tmp_path / "none.json")


# ── 사전 점검 ───────────────────────────────────────────────────────────
def _preflight(store, tmp_path, settings=None, **kw):
    s = settings or Settings(data_dir=tmp_path, **REAL)
    kw = {"now": FRI_0900, "config_path": live_json(tmp_path), "clock_offset": lambda x: 0.0} | kw
    return {c.name: c for c in run_preflight(s, store, **kw)}


def test_preflight_passes_when_everything_is_fine(store, tmp_path):
    r = _preflight(store, tmp_path)
    assert all(c.ok for c in r.values()), r
    assert not [e for e in store.events() if e["kind"] == "preflight_probe"]  # 쓰기 점검은 흔적을 남기지 않는다


def test_preflight_each_failure(store, tmp_path, monkeypatch):
    assert not _preflight(store, tmp_path, now=kst(2030, 1, 2, 9, 0))["휴장일 파일"].ok
    assert not _preflight(store, tmp_path, now=kst(2030, 1, 2, 9, 0))["비용 파일"].ok
    assert not _preflight(store, tmp_path, signal_mode="custom")["approved 스펙"].ok
    s = Settings(data_dir=tmp_path, **(REAL | {"strategy_id": "no-such"}))
    assert not _preflight(store, tmp_path, s)["approved 스펙"].ok

    def offline(servers):
        raise OSError("연결 없음")

    assert not _preflight(store, tmp_path, clock_offset=offline)["시계 오차"].ok
    emergency_halt(store, None, "점검")
    assert not _preflight(store, tmp_path)["비상정지 해제"].ok
    resume(store, "끝")
    cfg = json.loads(live_json(tmp_path).read_text())
    cfg["preflight"]["min_free_mb"] = 1e15
    (tmp_path / "big.json").write_text(json.dumps(cfg))
    assert not _preflight(store, tmp_path, config_path=tmp_path / "big.json")["디스크"].ok
    other = Store(store.path, "local", 1e7)
    other.conn.execute("BEGIN IMMEDIATE")
    store.conn.execute("PRAGMA busy_timeout=50")
    assert not _preflight(store, tmp_path)["DB 쓰기"].ok
    other.conn.rollback()
    ml = load_spec(draft_path("ma-cross-basic"))
    ml = ml.model_copy(update={"ml": ml.ml.model_copy(update={"enabled": True})})
    monkeypatch.setattr("qts.live.preflight.latest_approved", lambda *a: ml)
    assert not _preflight(store, tmp_path, models_root=tmp_path / "models")["채택 모델"].ok


def _pending(store, env="real", **kw):
    book = O.OrderBook(store, env)
    base = {"symbol": SEMIS[0], "name": "x", "side": "buy", "qty": 10, "limit_price": 1000, "ref_price": 1000}
    return book, book.create_pending(
        **(base | {"signal_price": 1000, "holdings_before": 0, "cycle_id": "c", "now": FRI_0900} | kw)
    )


def test_preflight_unresolved_lost_until_user_resolves(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    store = Store(tmp_path / "qts.db", "local", 1e7)
    book, o = _pending(store)
    o = book.transition(o, O.UNKNOWN)
    assert not _preflight(store, tmp_path)["미해결 UNKNOWN·LOST"].ok
    assert main(["orders-resolve", o.client_order_id, "--reason", "확인"]) == 1  # UNKNOWN 은 처리할 수 없다
    book.transition(o, O.LOST)
    assert not _preflight(store, tmp_path)["미해결 UNKNOWN·LOST"].ok
    assert main(["orders-resolve", o.client_order_id, "--reason", "앱에서 미접수 확인"]) == 0
    assert _preflight(store, tmp_path)["미해결 UNKNOWN·LOST"].ok
    assert book.get(o.id).status == O.LOST


# ── 괴리 리포트 ─────────────────────────────────────────────────────────
DRIFT_SYMS = SEMIS
DRIFT_FROM, DRIFT_TO = "2026-10-01", "2026-12-03"


def _drift_setup(tmp_path):
    cal = load_calendar()
    panel = mock_panel(DRIFT_SYMS, cal.trading_days("2026-01-02", DRIFT_TO))
    spec = StrategySpec.model_validate(
        {
            "id": "drift-test",
            "universe": DRIFT_SYMS,
            "entry": "sma(close, 5) > sma(close, 20)",
            "exit": "sma(close, 5) < sma(close, 20)",
        }
    )
    return spec, Settings(data_dir=tmp_path), (panel, cal, [])


def _fill(store, row, *, qty, filled, price):
    d = datetime.fromisoformat(row["date"] + "T00:30:00").replace(tzinfo=UTC)  # 09:30 KST
    book, o = _pending(
        store, "paper", symbol=row["symbol"], side=row["side"], qty=qty, limit_price=price, ref_price=price, now=d
    )
    o = book.transition(o, O.ACCEPTED, now=d, kis_order_no=str(o.id))
    status = O.FILLED if filled == qty else O.CANCELLED
    return book.transition(o, status, now=d, filled_qty=filled, avg_fill_price=price, fill_source="broker")


def test_drift_compares_fills_with_backtest(store, tmp_path):
    spec, s, inputs = _drift_setup(tmp_path)
    empty = build_drift(store, spec, s, DRIFT_FROM, DRIFT_TO, environment="paper", inputs=inputs)
    assert empty["compared"] == 0 and empty["only_backtest"] == len(empty["rows"]) >= 2
    first, second = empty["rows"][0], empty["rows"][1]
    worse = 1.01 if first["side"] == "buy" else 0.99
    _fill(store, first, qty=first["expected_qty"], filled=first["expected_qty"], price=first["expected_price"] * worse)
    _fill(store, second, qty=second["expected_qty"], filled=0, price=second["expected_price"])
    for day, eq in ((DRIFT_FROM, 10_000_000), (DRIFT_TO, 10_500_000)):
        summary = {"cash_balance": eq, "holdings_value": 0, "total_equity": eq}
        store.record_snapshot(day, summary, {"environment": "paper"}, positions={})
    d = build_drift(store, spec, s, DRIFT_FROM, DRIFT_TO, environment="paper", inputs=inputs)
    assert d["compared"] == 1 and d["slippage_pct"]["mean"] == pytest.approx(1.0, abs=0.001)  # + = 불리
    assert d["orders"] == 2 and d["unfilled_orders"] == 1 and d["only_actual"] == 0
    total = first["expected_qty"] + second["expected_qty"]
    assert d["unfilled_qty_rate"] == pytest.approx(second["expected_qty"] / total, abs=1e-4)
    r = d["returns"]
    assert r["actual_pct"] == 5.0 and r["diff_pct"] == pytest.approx(5.0 - r["backtest_pct"], abs=1e-3)
    assert "슬리피지" in to_markdown(d)
    assert write_drift(store, d, tmp_path / "reports").is_file()


def test_drift_without_backtest_data_still_compares_open(store, tmp_path):
    spec, s, (panel, cal, _) = _drift_setup(tmp_path)
    rows = build_drift(store, spec, s, DRIFT_FROM, DRIFT_TO, environment="paper", inputs=(panel, cal, []))["rows"]
    _fill(store, rows[0], qty=1, filled=1, price=rows[0]["expected_price"])
    close = panel.close.astype(float).copy()
    close.iloc[-1, 0] = float("nan")
    d = build_drift(
        store, spec, s, DRIFT_FROM, DRIFT_TO, environment="paper", inputs=(replace(panel, close=close), cal, [])
    )
    assert d["compared"] == 1 and d["rows"][0]["expected_qty"] is None and any("백테스트" in n for n in d["notes"])


# ── 진입 조건 ───────────────────────────────────────────────────────────
def _run_days(store, n=20, **override):
    days = [d.isoformat() for d in load_calendar().trading_days("2026-09-01", "2026-12-03")][-n:]
    base = {"mode": "kis_paper", "status": "ok", "cycle_id": "c", "reconcile": {"mismatch_count": 0}, "lost": 0}
    for d in days:
        store.log_event("run_day", base | {"date": d} | override)
    return days


def _ready(store, tmp_path, **kw):
    days = _run_days(store, **kw)

    class Mgr:
        env = "paper"

        def cancel_all(self, reason):
            return {"requested": 0, "failed": 0, "unresolved": 0}

    from qts.report.notify import Notifier

    emergency_halt(store, Mgr(), "점검", source="cli", notifier=Notifier(store))
    resume(store, "점검 끝")
    report = tmp_path / "drift.md"
    report.write_text("x")
    store.log_event(
        "drift", {"from": days[0], "to": days[-1], "environment": "paper", "compared": 3, "path": str(report)}
    )
    return days, report


def _failed(store):
    return {c.name for c in readiness.evaluate(store) if not c.ok}


def test_readiness_pass_and_table(store, tmp_path):
    _ready(store, tmp_path)
    conds = readiness.evaluate(store)
    assert readiness.passed(conds), conds
    assert "판정: 통과" in readiness.to_markdown(conds)


@pytest.mark.parametrize(
    ("kw", "expect"),
    [
        ({"n": 19}, "모의 운영 일수"),
        ({"mode": "mock"}, "모의 운영 일수"),
        ({"status": "no_orders"}, "모의 운영 일수"),
        ({"reconcile": {"mismatch_count": 1}}, "장부=잔고 불일치 0"),
        ({"reconcile": None}, "장부=잔고 불일치 0"),
        ({"lost": 1}, "LOST 0"),
    ],
)
def test_readiness_fails(store, tmp_path, kw, expect):
    _ready(store, tmp_path, **kw)
    assert expect in _failed(store)


def test_readiness_empty_lost_order_and_missing_report(store, tmp_path):
    assert len(_failed(store)) == 5
    _days, report = _ready(store, tmp_path)
    book, o = _pending(store, "paper", now=kst(2026, 12, 3, 9, 1))
    book.transition(book.transition(o, O.UNKNOWN), O.LOST)
    report.unlink()
    assert _failed(store) == {"LOST 0", "괴리 리포트"}


# ── 실전 TR 네트워크 0회 ────────────────────────────────────────────────
def test_real_lock_is_closed_and_direct_client_cannot_order():
    assert REAL_TRADING_UNLOCKED is False
    calls = []
    c = KISClient("k", "s", ACCOUNT, paper=False, transport=lambda *a, **kw: calls.append(a))
    with pytest.raises(OrderRejected, match="실전"):
        c.place_order(SEMIS[0], "buy", 1, 1000)
    assert calls == []


def test_network_guard_blocks_real_tr_and_udp():
    req = urllib.request.Request("https://openapi.koreainvestment.com:9443/x", headers={"tr_id": "TTTC0802U"})
    with pytest.raises(conftest.NetworkBlocked):
        urllib.request.urlopen(req)
    assert conftest.REAL_TR_CALLS.pop()  # 막힌 시도는 기록된다. 이 테스트 말고 남아 있으면 세션이 실패한다
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk, pytest.raises(conftest.NetworkBlocked):
        sk.sendto(b"x", ("127.0.0.1", 123))
