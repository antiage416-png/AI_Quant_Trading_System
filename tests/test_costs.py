"""비용 계산 — 연습 레포 day44 손계산 대조 + config/costs.json(PRD F-B2) 로드."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import pytest

from qts.backtest.costs import (
    CostSettings,
    calculate_trade,
    fill_price,
    floor_won,
    load_costs,
    maximum_buy_quantity,
    trade_cost,
)

D = Decimal


@pytest.fixture
def costs() -> CostSettings:
    return load_costs()


def test_config_matches_prd_f_b2(costs):
    assert costs.commission_rate == D("0.000140527")
    assert costs.slippage_rate == D("0.0005")
    assert costs.sell_tax_rate(2025, "KOSPI") == D("0.0015")
    assert costs.sell_tax_rate(2026, "KOSPI") == D("0.0020")
    assert costs.sell_tax_rate(2026, "KOSDAQ") == D("0.0020")
    assert costs.rounding == "floor_won_per_fill"


def test_unknown_year_is_error_not_guess(costs):
    with pytest.raises(ValueError, match="미등록"):
        costs.sell_tax_rate(2027, "KOSPI")


def test_day44_hand_calculation(costs):
    """day44 check_costs.main() 의 손계산 값 그대로(2025년 세율 0.15%)."""
    tax = costs.sell_tax_rate(2025, "KOSPI")
    cash = D("10000000")
    buy_open = D("55100")
    quantity = maximum_buy_quantity(cash, fill_price(buy_open, "buy", costs.slippage_rate), costs.commission_rate)
    assert quantity == 181
    buy = calculate_trade(buy_open, quantity, "buy", costs)
    assert buy["price"] == D("55127.55")
    assert buy["amount"] == D("9978086.55")
    assert buy["fee"] == D("1402") and buy["tax"] == 0
    cash += buy["cash_change"]
    assert cash == D("20511.45")
    assert cash + 181 * D("55900") == D("10138411.45")
    assert cash + 181 * D("54000") == D("9794511.45")

    sell = calculate_trade(D("53300"), 181, "sell", costs, tax)
    assert sell["price"] == D("53273.35")
    assert sell["amount"] == D("9642476.35")
    assert sell["fee"] == D("1355") and sell["tax"] == D("14463")
    assert buy["slippage_amount"] + sell["slippage_amount"] == D("9810.20")
    cash += sell["cash_change"]
    assert cash == D("9647169.80")
    assert cash / D("10000000") - 1 == D("-0.03528302")

    # 한 주 더 사면 예산 초과 → 최대 정수 수량
    one_more = calculate_trade(buy_open, 182, "buy", costs)
    assert one_more["amount"] + one_more["fee"] > D("10000000")


def test_max_quantity_boundaries(costs):
    rate = costs.commission_rate
    assert maximum_buy_quantity(D("10000000"), D("100000"), rate) == 99
    assert floor_won(D("100000") * 99 * rate) == D("1391")
    # 버림 전 비용으로 수량을 줄이지 않는다(100,014원 → 1주 가능)
    assert maximum_buy_quantity(D("100014"), D("100000"), rate) == 1
    assert maximum_buy_quantity(D("10000000"), D("100000"), D("0")) == 100
    assert maximum_buy_quantity(D("0"), D("100"), rate) == 0


def test_trade_cost_picks_tax_by_symbol_market_and_year(costs):
    q = 100
    old = trade_cost("005930.KS", date(2025, 12, 30), D("50000"), q, "sell", costs)
    new = trade_cost("005930.KS", date(2026, 1, 2), D("50000"), q, "sell", costs)
    kq = trade_cost("058470.KQ", date(2026, 1, 2), D("50000"), q, "sell", costs)
    amount = D("50000") * (1 - costs.slippage_rate) * q
    assert old["tax"] == floor_won(amount * D("0.0015"))
    assert new["tax"] == floor_won(amount * D("0.0020"))
    assert kq["tax"] == new["tax"]
    assert trade_cost("005930.KS", date(2026, 1, 2), D("50000"), q, "buy", costs)["tax"] == 0
    with pytest.raises(ValueError):
        trade_cost("AAPL", date(2026, 1, 2), D("100"), 1, "sell", costs)


@pytest.mark.parametrize(
    "args",
    [
        (D("0"), 1, "buy"),
        (D("-1"), 1, "buy"),
        (D("Infinity"), 1, "buy"),
        (D("100"), -1, "buy"),
        (D("100"), 1.5, "buy"),
        (D("100"), 1, "hold"),
    ],
)
def test_invalid_trade_inputs(costs, args):
    with pytest.raises(ValueError):
        calculate_trade(*args, costs)


def test_sell_requires_tax_rate(costs):
    with pytest.raises(ValueError, match="sell_tax_rate"):
        calculate_trade(D("100"), 1, "sell", costs)


def test_bad_config_rejected(tmp_path):
    raw = json.loads((load_costs.__globals__["CONFIG_DIR"] / "costs.json").read_text(encoding="utf-8"))
    raw["commission_rate"] = 1.5
    path = tmp_path / "costs.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="commission_rate"):
        load_costs(path)
