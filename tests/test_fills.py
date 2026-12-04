"""체결 규칙 — 연습 레포 day45 check_execution 예제(다음 시가 체결, 불가 시 취소, 자료 미확인 시 중단)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from qts.backtest.costs import load_costs
from qts.backtest.fills import HALTED, NO_OPEN, NORMAL, UNKNOWN, choose_action, process_open

D = Decimal
SYMBOL = "005930.KS"
INITIAL_CASH = D("10000000")


@pytest.fixture
def costs():
    return load_costs()


def run_case(events, costs, cash=INITIAL_CASH):
    shares = 0
    records = []
    for i, (signal, availability, base_open) in enumerate(events):
        action = choose_action(signal, shares)
        rec = process_open(SYMBOL, date(2025, 6, 2 + i), action, cash, shares, availability, base_open, costs)
        records.append(rec)
        cash, shares = rec["cash_after"], rec["shares_after"]
    return records


def test_buy_cancel_not_carried_over(costs):
    rows = run_case(
        [("golden_cross", HALTED, None), ("none", NORMAL, D("55100")), ("dead_cross", NORMAL, D("53300"))], costs
    )
    assert rows[0]["status"] == "cancelled"
    assert all(r["cash_after"] == D("10000000") and r["shares_after"] == 0 for r in rows)
    assert rows[1]["action"] == rows[2]["action"] == "none"  # 재주문 없음, 미보유 매도 없음


def test_sell_cancel_keeps_position_then_new_signal_fills(costs):
    rows = run_case(
        [
            ("golden_cross", NORMAL, D("55100")),
            ("dead_cross", NO_OPEN, None),
            ("none", NORMAL, D("53300")),
            ("golden_cross", NORMAL, D("55100")),  # 보유 중 추가 매수 없음
            ("dead_cross", NORMAL, D("53300")),
        ],
        costs,
    )
    assert rows[0]["shares_after"] == 181 and rows[0]["cash_after"] == D("20511.45")
    assert rows[1]["status"] == "cancelled"
    assert rows[2]["action"] == rows[3]["action"] == "none"
    assert all(rows[i]["cash_after"] == D("20511.45") and rows[i]["shares_after"] == 181 for i in (1, 2, 3))
    assert rows[-1]["cash_after"] == D("9647169.80") and rows[-1]["shares_after"] == 0
    assert sum(r["filled"] for r in rows) == 2
    for r in rows:
        if not r["filled"]:
            assert r["cash_after"] == r["cash_before"] and r["shares_after"] == r["shares_before"]
            assert r["quantity"] == 0 and r["commission"] == r["tax"] == r["slippage_amount"] == 0


@pytest.mark.parametrize(
    "availability,price",
    [(UNKNOWN, None), (NORMAL, D("0")), (NORMAL, None), (NORMAL, D("Infinity")), ("??", D("100"))],
)
def test_unverified_or_bad_data_stops(costs, availability, price):
    with pytest.raises(ValueError):
        process_open(SYMBOL, date(2025, 6, 2), "buy", D("10000000"), 0, availability, price, costs)


def test_cannot_afford_one_share_stops(costs):
    with pytest.raises(ValueError, match="한 주도"):
        process_open(SYMBOL, date(2025, 6, 2), "buy", D("100"), 0, NORMAL, D("55100"), costs)


def test_unknown_signal_rejected():
    with pytest.raises(ValueError):
        choose_action("buy_now", 0)


def test_tax_follows_fill_year(costs):
    """같은 거래라도 체결일 연도의 세율(2026: 0.20%)을 쓴다."""
    a = process_open(SYMBOL, date(2025, 12, 30), "sell", D("0"), 181, NORMAL, D("53300"), costs)
    b = process_open(SYMBOL, date(2026, 1, 2), "sell", D("0"), 181, NORMAL, D("53300"), costs)
    assert a["tax"] == D("14463")
    assert b["tax"] == D("19284")  # floor(9,642,476.35 × 0.002)
