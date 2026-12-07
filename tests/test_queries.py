"""챗봇 조회 함수 (qts/store/queries.py) — 함수 단위 테스트. 읽기 전용 연결로도 같은 결과."""

from __future__ import annotations

import json
import sqlite3

import pytest
from _live import SEMIS, Clock, kst, live_cycle
from test_cycle import FakeMarket as PaperMarket
from test_cycle import _settings

from qts.broker import orders as O
from qts.engine import cycle as C
from qts.engine.halt import emergency_halt
from qts.engine.run_day import RunDay
from qts.store import Store, queries


@pytest.fixture
def live_db(tmp_path):
    clock = Clock(kst(2026, 12, 4, 8, 50))
    cyc = live_cycle(tmp_path, clock)
    RunDay(cyc, clock=clock, sleep=clock.sleep, reports_dir=tmp_path / "r").run()
    return cyc


def test_account_status_live(live_db):
    a = queries.account_status(live_db.store)
    assert a["source"] == "broker" and a["mode"] == "mock"
    assert a["total_equity"] > 0 and a["cash"] >= 0
    assert {p["symbol"] for p in a["positions"]} == set(SEMIS) and all(p["bot_owned"] for p in a["positions"])
    assert a["open_orders"] == 0 and a["snapshot"]["date"] == "2026-12-04"
    json.dumps(a)


def test_account_status_paper(tmp_path):
    s = _settings(tmp_path)
    store = Store(tmp_path / "p.db", "u", s.initial_capital)
    C.Cycle(s, store=store, market=PaperMarket(), broker=None, signal_mode="custom").run_cycle()
    a = queries.account_status(store)
    assert a["source"] == "paper_ledger" and a["mode"] == "paper"
    assert {p["symbol"] for p in a["positions"]} == set(store.positions())


def test_orders_filters_and_normalized_status(live_db, tmp_path):
    rows = queries.orders(live_db.store)
    assert len(rows) == 3 and all(r["status"] == O.FILLED for r in rows)
    assert all(r["client_order_id"].startswith("coid-") and r["slippage_pct"] is not None for r in rows)
    assert queries.orders(live_db.store, status="LOST") == []
    assert len(queries.orders(live_db.store, symbol=SEMIS[0])) == 1
    assert queries.orders(live_db.store, since="2099-01-01") == []
    # paper 가상 체결 행은 FILLED/SKIPPED 로 보인다
    s = _settings(tmp_path)
    store = Store(tmp_path / "p.db", "u", s.initial_capital)
    C.Cycle(s, store=store, market=PaperMarket(), broker=None, signal_mode="custom").run_cycle()
    assert {r["status"] for r in queries.orders(store)} <= {"FILLED", "SKIPPED"}


def test_risk_status(live_db):
    emergency_halt(live_db.store, live_db.orders, "테스트")
    r = queries.risk_status(live_db.store)
    assert r["kill_switch"] is True and r["auto_enabled"] is False and r["halt_reason"] == "테스트"
    assert r["lost_today"] == 0 and r["open_orders"] == 0
    assert any(a["kind"] == "halt" for a in r["recent_alerts"])
    assert r["var_cvar"]["var_pct"] > 0 and 0 < r["hhi"] <= 1 and r["risk_contribution"]
    json.dumps(r)


def test_recent_cycles_compact_has_v1_keys(live_db):
    rows = queries.recent_cycles(live_db.store, limit=5)
    assert rows and set(queries.V1_KEYS) <= set(rows[0])
    assert "signals" not in rows[0] and "trades" not in rows[0]
    full = queries.recent_cycles(live_db.store, limit=1, compact=False)[0]
    assert "signals" in full


def test_performance_from_snapshots(live_db):
    store = live_db.store
    store.record_snapshot("2026-12-07", {"cash_balance": 1, "holdings_value": 1, "total_equity": 9_500_000})
    store.record_snapshot("2026-12-08", {"cash_balance": 1, "holdings_value": 1, "total_equity": 9_975_000})
    p = queries.performance(store)
    assert p["days"] == 3 and p["fills"] == 3 and p["avg_slippage_pct"] is not None
    assert p["max_drawdown_pct"] < 0
    assert p["daily"][-1]["return_pct"] == pytest.approx(5.0)
    assert queries.performance(store, start="2026-12-07")["days"] == 2


def test_strategy_info_custom_and_spec(live_db, tmp_path, monkeypatch):
    info = queries.strategy_info(live_db.store)
    assert info["signal_mode"] == "custom" and info["spec"] is None
    from test_cycle import _approved_spec

    spec = _approved_spec(tmp_path / "strategies")
    monkeypatch.setattr("qts.strategy.spec.latest_approved", lambda sid: spec)
    info = queries.strategy_info(live_db.store, spec.id)
    assert info["spec"]["id"] == spec.id and info["spec"]["max_symbols"] == 2


def test_open_readonly_reads_same_and_cannot_write(live_db):
    ro = queries.open_readonly(live_db.store.path, live_db.store.user_id)
    try:
        assert queries.orders(ro) == queries.orders(live_db.store)
        assert queries.account_status(ro)["total_equity"] == queries.account_status(live_db.store)["total_equity"]
        with pytest.raises(sqlite3.OperationalError):
            ro.conn.execute("DELETE FROM orders")
    finally:
        ro.close()
