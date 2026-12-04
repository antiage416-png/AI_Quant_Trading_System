"""주문 상태 기계 (PRD F-O1·F-O2) — 허용/금지 전이 전부, 체결 수량 규칙, PENDING 선커밋, client_order_id."""

from __future__ import annotations

import itertools
import re
import sqlite3
from datetime import UTC, datetime

import pytest

from qts.broker import orders as O
from qts.broker.mock import MockBroker
from qts.engine.execution import OrderManager
from qts.store import Store

# 테스트가 표를 따로 적는다 — orders.TRANSITIONS 를 실수로 고치면 여기서 걸린다.
EXPECTED = {
    "PENDING": {"ACCEPTED", "REJECTED", "UNKNOWN"},
    "UNKNOWN": {"UNKNOWN", "ACCEPTED", "PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELLED", "LOST"},
    "ACCEPTED": {"PARTIALLY_FILLED", "FILLED", "CANCEL_REQUESTED", "CANCELLED", "REJECTED"},
    "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "FILLED", "CANCEL_REQUESTED", "CANCELLED"},
    "CANCEL_REQUESTED": {"CANCEL_REQUESTED", "CANCELLED", "FILLED"},
    "LOST": {"ACCEPTED", "PARTIALLY_FILLED", "FILLED", "CANCELLED", "REJECTED"},
    "FILLED": set(),
    "REJECTED": set(),
    "CANCELLED": set(),
}
PAIRS = list(itertools.product(O.STATUSES, O.STATUSES))


def test_status_list_is_prd_f_o1():
    assert set(O.STATUSES) == set(EXPECTED) and len(O.STATUSES) == 9
    assert O.TERMINAL == {"FILLED", "REJECTED", "CANCELLED"}
    assert "LOST" in O.SELL_RESERVING and "LOST" not in O.OPEN


@pytest.mark.parametrize(("src", "dst"), PAIRS, ids=[f"{a}->{b}" for a, b in PAIRS])
def test_every_transition_allowed_or_forbidden(src, dst):
    allowed = dst in EXPECTED[src]
    assert O.can_transition(src, dst) is allowed
    if allowed:
        O.check_transition(src, dst)
    else:
        with pytest.raises(O.InvalidTransition):
            O.check_transition(src, dst)


def test_unknown_state_names_rejected():
    assert not O.can_transition("PENDING", "DONE")
    with pytest.raises(O.InvalidTransition):
        O.check_transition("filled", "FILLED")


@pytest.fixture
def book(tmp_path):
    store = Store(tmp_path / "o.db", "u", 10_000_000)
    return O.OrderBook(store, "mock")


def _pending(book, qty=10, **kw):
    base = dict(
        symbol="005930.KS",
        name="삼성전자",
        side="buy",
        qty=qty,
        limit_price=71_000,
        ref_price=71_000,
        signal_price=70_000,
        holdings_before=0,
        cycle_id=None,
    )
    return book.create_pending(**(base | kw))


def test_fill_quantity_rules(book):
    o = book.transition(_pending(book), O.ACCEPTED, kis_order_no="1")
    with pytest.raises(O.InvalidTransition):
        book.transition(o, O.FILLED, filled_qty=5)  # FILLED 는 전량
    with pytest.raises(O.InvalidTransition):
        book.transition(o, O.PARTIALLY_FILLED, filled_qty=0)
    with pytest.raises(O.InvalidTransition):
        book.transition(o, O.PARTIALLY_FILLED, filled_qty=11)  # 주문 수량 초과
    o = book.transition(o, O.PARTIALLY_FILLED, filled_qty=4)
    o = book.transition(o, O.PARTIALLY_FILLED, filled_qty=6)  # 같은 상태에서 체결 증가는 허용
    with pytest.raises(O.InvalidTransition):
        book.transition(o, O.PARTIALLY_FILLED, filled_qty=5)  # 감소 금지
    o = book.transition(o, O.FILLED, filled_qty=10)
    assert o.status == O.FILLED and o.remaining == 0
    with pytest.raises(O.InvalidTransition):
        book.transition(o, O.CANCELLED)  # 끝 상태


def test_same_state_update_only_for_allowed_states(book):
    o = book.transition(_pending(book), O.ACCEPTED, kis_order_no="1")
    with pytest.raises(O.InvalidTransition):
        book.transition(o, O.ACCEPTED)
    with pytest.raises(ValueError):
        book.touch(o, status=O.FILLED)  # touch 로 상태를 바꿀 수 없다


def test_client_order_id_is_hash_of_uid_symbol_side_date_seq(book):
    a = _pending(book)
    b = _pending(book)
    c = _pending(book, side="sell")
    assert re.fullmatch(r"coid-[0-9a-f]{20}", a.client_order_id)
    assert len({a.client_order_id, b.client_order_id, c.client_order_id}) == 3
    day = O.kst_date(a.created_at)
    assert a.client_order_id == O.make_client_order_id("u", "005930.KS", "buy", day, 1)
    assert b.client_order_id == O.make_client_order_id("u", "005930.KS", "buy", day, 2)
    assert c.client_order_id == O.make_client_order_id("u", "005930.KS", "sell", day, 1)


def test_pending_row_is_committed_before_send(tmp_path):
    """F-O2: 브로커가 주문을 받는 순간 DB(다른 연결)에 PENDING 행이 이미 있어야 한다."""
    store = Store(tmp_path / "p.db", "u", 10_000_000)
    seen = []

    class Spy(MockBroker):
        def place_order(self, symbol, side, quantity, price, order_type="LIMIT"):
            other = sqlite3.connect(tmp_path / "p.db")
            seen.extend(other.execute("SELECT status, client_order_id FROM orders").fetchall())
            other.close()
            return super().place_order(symbol, side, quantity, price, order_type)

    mgr = OrderManager(store, Spy(10_000_000), clock=lambda: datetime(2026, 12, 4, 0, 1, tzinfo=UTC))
    o = mgr.submit(
        symbol="005930.KS",
        name="삼성전자",
        side="buy",
        qty=3,
        limit_price=71_000,
        ref_price=71_000,
        signal_price=70_500,
        holdings_before=0,
        cycle_id=None,
    )
    assert seen == [("PENDING", o.client_order_id)]
    assert o.status == O.ACCEPTED and o.kis_order_no
