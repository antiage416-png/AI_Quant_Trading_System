"""사이클 로그 스키마 v1 (PRD §4.9, 작업 12) — 모든 사이클 경로의 로그가 docs/schema/cycle_log.schema.json 을 통과한다."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from _live import CANDLES, Clock, FakeMarket, kst, live_cycle
from test_cycle import FakeMarket as PaperMarket
from test_cycle import _approved_spec, _settings

from qts.broker.mock import MockBroker
from qts.engine import cycle as C
from qts.engine.halt import emergency_halt
from qts.store import Store
from qts.store.jsonschema_lite import SchemaError, check_schema, validate

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs" / "schema" / "cycle_log.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _check(log: dict) -> None:
    payload = json.loads(json.dumps(log, ensure_ascii=False, default=str))  # 저장되는 모양 그대로
    validate(payload, SCHEMA)
    try:
        import jsonschema  # 선택: 설치돼 있으면 표준 검증기로도 확인
    except ImportError:
        return
    jsonschema.validate(payload, SCHEMA)


def test_schema_file_uses_only_supported_keywords():
    check_schema(SCHEMA)
    assert C.CYCLE_LOG_SCHEMA_VERSION == 2 and SCHEMA["properties"]["schema_version"]["enum"] == [1, 2]
    with pytest.raises(SchemaError):
        check_schema({"type": "object", "oneOf": []})


def test_live_cycle_logs_validate(tmp_path):
    clock = Clock(kst(2026, 12, 4, 9, 0, 30))
    cyc = live_cycle(tmp_path, clock)
    first = cyc.run_cycle()
    _check(first)
    assert first["candidates"] and all(c["order"]["status"] == "ACCEPTED" for c in first["candidates"])
    assert all(c["sizing"]["final"] == c["qty"] for c in first["candidates"])
    clock.advance(minutes=31)
    _check(cyc.run_cycle())  # 체결 확인 + 쿨다운 생략이 섞인 사이클
    stored = cyc.store.cycles(limit=None)
    assert len(stored) == 2
    for log in stored:
        _check(log)


def test_paper_spec_cycle_logs_validate(tmp_path, monkeypatch):
    spec = _approved_spec(tmp_path / "strategies")
    monkeypatch.setattr(C, "latest_approved", lambda sid: spec if sid == spec.id else None)
    s = _settings(tmp_path, strategy_id=spec.id)
    store = Store(tmp_path / "s.db", "u", s.initial_capital)
    market = PaperMarket()
    cyc = C.Cycle(s, store=store, market=market, broker=None, signal_mode="spec")
    for _ in range(5):
        log = cyc.run_cycle()
        _check(log)
        market.advance()
    assert log["mode"] == "paper" and log["spec_id"] == f"{spec.id}@{spec.version}"
    assert {c["decision"] for c in log["candidates"]} <= {"BUY", "SELL", "HOLD", "NONE", "ERROR"}


@pytest.mark.parametrize("signal_mode", ["custom", "legacy"])
def test_paper_other_modes_validate(tmp_path, signal_mode):
    s = _settings(tmp_path, risk_max_orders_per_day=2)
    store = Store(tmp_path / "c.db", "u", s.initial_capital)
    log = C.Cycle(s, store=store, market=PaperMarket(), broker=None, signal_mode=signal_mode).run_cycle()
    _check(log)
    _check(C.Cycle(s, store=store, market=PaperMarket(), broker=None, signal_mode=signal_mode).run_cycle(dry_run=True))


def test_special_paths_validate(tmp_path):
    clock = Clock(kst(2026, 12, 4, 9, 0, 30))
    # 잔고 오류
    broker = MockBroker(10_000_000, clock=clock)
    broker.inject("balance_error")
    _check(live_cycle(tmp_path / "a", clock, broker=broker).run_cycle())
    # 기준일 종가 미확정
    stale = FakeMarket({k: v[:-1] for k, v in CANDLES.items()})
    _check(live_cycle(tmp_path / "b", clock, market=stale).run_cycle())
    # 장외
    _check(live_cycle(tmp_path / "c", Clock(kst(2026, 12, 4, 8, 0))).run_cycle())
    # 비상정지
    cyc = live_cycle(tmp_path / "d", clock)
    emergency_halt(cyc.store, cyc.orders, "점검")
    halted = cyc.run_cycle()
    _check(halted)
    assert halted["risk"]["halt"] is True


def test_schema_rejects_broken_logs(tmp_path):
    log = live_cycle(tmp_path, Clock(kst(2026, 12, 4, 9, 0, 30))).run_cycle()
    payload = json.loads(json.dumps(log, default=str))
    for mutate in (
        lambda p: p.pop("candidates"),
        lambda p: p.update(mode="live"),
        lambda p: p["risk"].update(halt="no"),
        lambda p: p["candidates"][0].update(decision="BUY!"),
        lambda p: p.update(orders=["123"]),
        lambda p: p["risk"]["skipped"].append({"symbol": "x", "reason": "Sector Cap", "detail": ""}),
        lambda p: p.update(cycle_id="2026-12-04 09:00"),
    ):
        broken = copy.deepcopy(payload)
        mutate(broken)
        with pytest.raises(ValueError):
            validate(broken, SCHEMA)


def test_schema_doc_lists_every_required_key():
    doc = (SCHEMA_PATH.parent / "cycle_log.md").read_text(encoding="utf-8")
    for key in SCHEMA["required"]:
        assert f"`{key}`" in doc
