"""회계 손계산 대조 1건 — 연습 레포 accounting-day48/check_accounting.py 예시와 0원 차이로 일치해야 한다.

초기 1,000만원 → 2025년 시가 55,100원 매수(181주) → 시가 53,300원 전량 매도 → 9,647,169.80원.
qts 의 비용 설정(config/costs.json)과 체결 함수(process_open)로 같은 결과가 나오는지 본다.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from qts.backtest.costs import floor_won, load_costs, maximum_buy_quantity
from qts.backtest.fills import NORMAL, process_open

D = Decimal


def test_day48_round_trip_matches_hand_calculation():
    costs = load_costs()
    initial = D("10000000")
    buy = process_open("005930.KS", date(2025, 6, 2), "buy", initial, 0, NORMAL, D("55100"), costs)
    assert buy["quantity"] == 181
    assert buy["cash_after"] == D("20511.45")
    # 매수 후 현금 + 매수 체결금액 + 수수료 = 초기 자금
    assert buy["cash_after"] + buy["price"] * 181 + buy["commission"] == initial

    sell = process_open(
        "005930.KS", date(2025, 6, 4), "sell", buy["cash_after"], buy["shares_after"], NORMAL, D("53300"), costs
    )
    assert sell["price"] == D("53273.35")
    assert sell["commission"] == D("1355") and sell["tax"] == D("14463")
    assert sell["cash_after"] == D("9647169.80") and sell["shares_after"] == 0
    profit = sell["cash_after"] - initial
    assert profit == D("-352830.20")
    assert profit / initial == D("-0.03528302")


def test_day48_fee_shrinks_quantity_example():
    """현금 10,000원·가격 100원(슬리피지 반영 후) → 100주는 10,001원이라 99주, 필요 9,901원·잔액 99원."""
    rate = load_costs().commission_rate
    qty = maximum_buy_quantity(D("10000"), D("100"), rate)
    assert qty == 99
    payment = D("100") * qty + floor_won(D("100") * qty * rate)
    assert payment == D("9901")
    assert D("10000") - payment == D("99")
