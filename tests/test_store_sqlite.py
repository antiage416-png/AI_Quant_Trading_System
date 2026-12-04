"""SQLite 저장소 — 스키마·WAL·트랜잭션 원자성·사이클-주문 연결·감사 로그."""

from __future__ import annotations

import sqlite3

import pytest

from qts.risk import risk_guard
from qts.store import Store, StoreError
from qts.store.schema import LATEST_VERSION


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "qts.db", "local", 1_000_000)
    yield s
    s.close()


def tables(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_schema_and_wal(store):
    assert {"cycles", "orders", "snapshots", "events", "risk_state", "positions", "cash"} <= tables(store.conn)
    assert store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert store.conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == LATEST_VERSION


def test_reopen_does_not_reapply_migrations(tmp_path, store):
    again = Store(store.path, "local", 1_000_000)
    assert again.conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == LATEST_VERSION
    again.close()


def test_trade_is_atomic(store, monkeypatch):
    """주문 기록 INSERT 가 실패하면 현금·보유 변경도 롤백된다."""

    def boom(*a, **k):
        raise sqlite3.OperationalError("디스크 오류 흉내")

    monkeypatch.setattr(store, "_insert_order", boom)
    with pytest.raises(sqlite3.OperationalError):
        store.execute_trade("005930.KS", "삼성전자", "buy", 10_000, 10, "테스트")
    assert store.cash == 1_000_000
    assert store.positions() == {}
    assert store.conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0


def test_orders_link_to_cycle_and_keep_original_shape(store):
    cid = store.new_cycle_id()
    store.execute_trade("005930.KS", "삼성전자", "buy", 10_000, 3, "테스트", cycle_id=cid)
    store.execute_trade("005930.KS", "삼성전자", "sell", 10_000, 9, "테스트", cycle_id=cid)
    store.append_cycle({"cycle_id": cid, "time": "2026-12-04 00:00:00", "trades": []})
    rows = store.orders(limit=10)
    assert [(o["action"], o["quantity"], o["status"]) for o in rows] == [("buy", 3, "filled"), ("sell", 3, "filled")]
    assert {o["cycle_id"] for o in rows} == {cid}
    assert store.last_cycle()["cycle_id"] == cid
    assert cid.endswith("#1") and "+09:00" in cid
    assert store.new_cycle_id().endswith("#1") or store.new_cycle_id() != cid


def test_cash_cannot_go_negative(store):
    with pytest.raises(sqlite3.IntegrityError):
        with store.conn:
            store.conn.execute("UPDATE cash SET cash_balance = -1 WHERE user_id = 'local'")


def test_risk_state_roundtrip_and_audit(store):
    risk_guard.halt(store, "수동 테스트")
    again = Store(store.path, "local", 1_000_000)
    assert again.risk["kill_switch"] is True
    assert again.risk["halt_reason"] == "수동 테스트"
    risk_guard.resume(again)
    third = Store(store.path, "local", 1_000_000)
    assert third.risk["kill_switch"] is False and "halted_at" not in third.risk
    assert [e["kind"] for e in third.events()] == ["halt", "resume"]
    again.close()
    third.close()


def test_snapshot_upsert(store):
    summary = {"cash_balance": 100.0, "holdings_value": 50.0, "total_equity": 150.0}
    store.record_snapshot("2026-12-04", summary)
    store.record_snapshot("2026-12-04", {**summary, "total_equity": 160.0})
    snaps = store.snapshots()
    assert len(snaps) == 1 and snaps[0]["total_equity"] == 160.0


def test_reset_clears_ledger_keeps_events(store):
    store.execute_trade("005930.KS", "삼성전자", "buy", 10_000, 3, "테스트")
    risk_guard.halt(store, "x")
    store.reset()
    assert store.cash == 1_000_000 and store.positions() == {} and store.orders() == []
    assert store.risk["kill_switch"] is False
    assert [e["kind"] for e in store.events()] == ["halt", "reset"]


def test_accounts_are_separate(tmp_path):
    a = Store(tmp_path / "qts.db", "a", 1_000_000)
    b = Store(tmp_path / "qts.db", "b", 500_000)
    a.execute_trade("005930.KS", "삼성전자", "buy", 10_000, 3, "테스트")
    assert b.cash == 500_000 and b.positions() == {}
    a.close()
    b.close()


def test_refuses_legacy_json_file(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"version": 1, "accounts": {}}', encoding="utf-8")
    with pytest.raises(StoreError, match="migrate-state"):
        Store(path, "local", 1_000_000)
    assert path.read_text(encoding="utf-8").startswith("{")  # 덮어쓰지 않았다
