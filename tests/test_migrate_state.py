"""state.json → SQLite 일회성 이전. 픽스처는 원본 local-py 를 mock 시세로 2사이클 돌려 만든 실제 파일."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from qts.store import Store, StoreError, migrate_state_file

FIXTURE = Path(__file__).parent / "fixtures" / "local_py_state.json"


@pytest.fixture
def state(tmp_path) -> Path:
    path = tmp_path / "state.json"
    shutil.copy(FIXTURE, path)
    return path


def test_migrate_preserves_ledger(state, tmp_path):
    src = json.loads(state.read_text(encoding="utf-8"))["accounts"]["local"]
    summary = migrate_state_file(state, tmp_path / "qts.db")
    assert summary["local"]["orders"] == len(src["orders"])
    assert summary["local"]["cycles"] == len(src["cycles"])

    store = Store(tmp_path / "qts.db", "local", 123)  # 이미 있는 계정이면 initial_capital 인자는 무시
    assert store.cash == pytest.approx(src["cash_balance"])
    assert store.initial == src["initial_capital"]
    assert store.positions() == {s: p for s, p in src["positions"].items() if p["quantity"] > 0}
    assert [(o["symbol"], o["action"], o["quantity"], o["status"]) for o in store.orders(limit=None)] == [
        (o["symbol"], o["action"], o["quantity"], o["status"]) for o in src["orders"]
    ]
    assert store.risk == src["risk"]
    assert store.last_cycle()["time"] == src["cycles"][-1]["time"]
    assert [e["kind"] for e in store.events()] == ["migrate_state"]
    store.close()
    assert json.loads(state.read_text(encoding="utf-8"))["accounts"]["local"] == src  # 원본 불변


def test_second_migration_requires_force(state, tmp_path):
    db = tmp_path / "qts.db"
    migrate_state_file(state, db)
    with pytest.raises(StoreError, match="--force"):
        migrate_state_file(state, db)
    summary = migrate_state_file(state, db, force=True)
    store = Store(db, "local", 0)
    assert len(store.orders(limit=None)) == summary["local"]["orders"]
    store.close()


def test_failed_migration_rolls_back(tmp_path):
    bad = tmp_path / "state.json"
    bad.write_text(
        json.dumps({"accounts": {"x": {"initial_capital": 1, "cash_balance": -5, "positions": {}, "orders": []}}}),
        encoding="utf-8",
    )
    db = tmp_path / "qts.db"
    with pytest.raises(sqlite3.IntegrityError):  # cash_balance >= 0 CHECK
        migrate_state_file(bad, db)
    store = Store(db, "probe", 0)
    assert store.conn.execute("SELECT COUNT(*) FROM cash WHERE user_id = 'x'").fetchone()[0] == 0
    store.close()


@pytest.mark.parametrize("content", ["not json", "{}", '{"accounts": {}}'])
def test_rejects_non_state_files(tmp_path, content):
    path = tmp_path / "state.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(StoreError):
        migrate_state_file(path, tmp_path / "qts.db")
