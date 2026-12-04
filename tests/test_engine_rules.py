"""엔진 규칙 — 거래정지·시가 없음(취소, 이월 없음), 결측(중단), 손절, 최대 종목 수, 장부, 기준선."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from qts.backtest.costs import load_costs
from qts.backtest.engine import BacktestParams, DataMissingError, run_backtest
from qts.data.panel import panel_from_rows

D = Decimal
DAYS = ["2025-06-02", "2025-06-04", "2025-06-05", "2025-06-09", "2025-06-10"]
FULL = BacktestParams(per_trade_budget=D("10000000"), max_position_pct=D("100"), max_symbols=1)


def sig(values: dict[str, list[int]], days=DAYS) -> pd.DataFrame:
    return pd.DataFrame(values, index=pd.DatetimeIndex(pd.to_datetime(days)), dtype="int64")


def flat(symbol="005930.KS", price=10000, days=DAYS, **override):
    rows = {d: (price, price) for d in days}
    rows.update(override)
    return {symbol: rows}


@pytest.fixture
def costs():
    return load_costs()


def run(panel_rows, signals, costs, params=FULL, **kw):
    return run_backtest(signals, panel_from_rows(panel_rows), None, costs, DAYS[0], DAYS[-1], params=params, **kw)


def test_halted_buy_is_cancelled_not_carried(costs):
    """6/4 거래정지(거래량 0) → 6/2 신호의 매수 취소. 6/4 신호가 0 이면 6/5 에도 사지 않는다(이월 없음)."""
    rows = flat(**{"2025-06-04": (10000, 10000, 0)})
    r = run(rows, sig({"005930.KS": [1, 0, 0, 0, 0]}), costs)
    assert [(o["date"], o["status"], o["note"]) for o in r.orders] == [(date(2025, 6, 4), "cancelled", "halted")]
    assert r.equity["cash"].tolist() == [D("10000000")] * 5


def test_halted_buy_then_new_signal_buys_next_day(costs):
    """취소 후에도 상태 신호가 계속 1 이면 다음 날 신호로 **새 주문**을 낸다."""
    rows = flat(**{"2025-06-04": (10000, 10000, 0)})
    r = run(rows, sig({"005930.KS": [1, 1, 1, 1, 1]}), costs)
    assert [(o["date"], o["status"], o["signal_date"]) for o in r.orders] == [
        (date(2025, 6, 4), "cancelled", date(2025, 6, 2)),
        (date(2025, 6, 5), "filled", date(2025, 6, 4)),
    ]


def test_missing_open_cancels_sell_and_keeps_position(costs):
    rows = flat(**{"2025-06-09": (None, 10000)})
    r = run(rows, sig({"005930.KS": [1, 1, 0, 1, 1]}), costs)
    statuses = [(o["date"], o["side"], o["status"], o.get("note")) for o in r.orders]
    assert statuses == [(date(2025, 6, 4), "buy", "filled", None), (date(2025, 6, 9), "sell", "cancelled", "no_open")]
    assert r.equity["positions"].tolist() == [0, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "override",
    [
        {"2025-06-05": (10000, None)},  # 종가 결측
        {"2025-06-05": (10000, 0)},  # 0 이하 가격
    ],
)
def test_missing_close_in_range_stops(costs, override):
    with pytest.raises(DataMissingError, match="2025-06-05"):
        run(flat(**override), sig({"005930.KS": [1, 1, 1, 1, 1]}), costs)


def test_missing_trading_day_row_stops(costs):
    days = [d for d in DAYS if d != "2025-06-05"]
    with pytest.raises(DataMissingError, match="누락"):
        run(flat(days=days), sig({"005930.KS": [1, 1, 1, 1]}, days), costs)


def test_non_trading_day_row_stops(costs):
    rows = flat(days=[*DAYS, "2025-06-06"])  # 6/6 현충일
    with pytest.raises(DataMissingError, match="거래일이 아닌"):
        run(rows, sig({"005930.KS": [1, 1, 1, 1, 1]}), costs)


def test_missing_signal_stops(costs):
    with pytest.raises(DataMissingError, match="신호"):
        run(flat(), sig({"005930.KS": [1, 1, 1, 1]}, DAYS[:4]), costs)


def test_unregistered_calendar_year_stops(costs):
    days = ["2024-12-30"]
    with pytest.raises(ValueError, match="2024"):
        run_backtest(
            sig({"005930.KS": [1]}, days),
            panel_from_rows(flat(days=days)),
            None,
            costs,
            "2024-12-30",
            "2024-12-30",
            params=FULL,
        )


def test_stop_loss_judged_on_close_exits_next_open_and_blocks_reentry(costs):
    """6/4 매수(10,005 체결) → 6/5 종가 9,000 ≤ 10,005×0.93 → 6/9 시가 청산. 신호가 계속 1 이어도 재진입 안 함."""
    rows = flat(**{"2025-06-05": (10000, 9000), "2025-06-09": (9100, 9200), "2025-06-10": (9300, 9300)})
    params = BacktestParams(
        per_trade_budget=D("10000000"), max_position_pct=D("100"), max_symbols=1, stop_loss_pct=D("7")
    )
    r = run(rows, sig({"005930.KS": [1, 1, 1, 1, 1]}), costs, params=params)
    fills = [(o["date"], o["side"], o["reason"]) for o in r.orders if o["status"] == "filled"]
    assert fills == [(date(2025, 6, 4), "buy", "signal_entry"), (date(2025, 6, 9), "sell", "stop_loss")]
    assert r.round_trips[0]["exit_reason"] == "stop_loss"
    assert r.equity["positions"].tolist()[-1] == 0


def test_stop_loss_reentry_after_signal_resets(costs):
    rows = flat(**{"2025-06-05": (10000, 9000)})
    params = BacktestParams(
        per_trade_budget=D("10000000"), max_position_pct=D("100"), max_symbols=1, stop_loss_pct=D("7")
    )
    r = run(rows, sig({"005930.KS": [1, 1, 1, 0, 1]}), costs, params=params)
    fills = [(o["date"], o["side"]) for o in r.orders if o["status"] == "filled"]
    assert fills == [(date(2025, 6, 4), "buy"), (date(2025, 6, 9), "sell")]  # 6/10 신호 1 은 구간 밖에서 체결


def test_max_symbols_and_score_ranking(costs):
    rows = {**flat("005930.KS"), **flat("000660.KS"), **flat("035420.KS")}
    s = sig({"005930.KS": [1] * 5, "000660.KS": [1] * 5, "035420.KS": [1] * 5})
    scores = pd.DataFrame({"005930.KS": 1.0, "000660.KS": 3.0, "035420.KS": 2.0}, index=s.index)
    params = BacktestParams(per_trade_budget=D("1000000"), max_position_pct=D("30"), max_symbols=2)
    r = run(rows, s, costs, params=params, scores=scores)
    bought = [o["symbol"] for o in r.orders if o["status"] == "filled"]
    assert bought == ["000660.KS", "035420.KS"]
    assert max(r.equity["positions"]) == 2


def test_weight_cap_and_budget_limit_quantity(costs):
    params = BacktestParams(per_trade_budget=D("5000000"), max_position_pct=D("10"), max_symbols=1)
    r = run(flat(), sig({"005930.KS": [1] * 5}), costs, params=params)
    buy = r.orders[0]
    assert buy["qty"] == 99  # 1,000만 × 10% = 100만 / 10,005원 → 99주 (예산 500만보다 작음)


def test_cannot_afford_is_skip_not_error(costs):
    params = BacktestParams(
        initial_capital=D("5000"), per_trade_budget=D("5000"), max_position_pct=D("100"), max_symbols=1
    )
    r = run(flat(), sig({"005930.KS": [1] * 5}), costs, params=params)
    assert {o["status"] for o in r.orders} == {"skipped"}
    assert r.equity["cash"].tolist() == [D("5000")] * 5


def test_ledger_identity_every_bar(costs):
    rows = {**flat("005930.KS", 10000), **flat("058470.KQ", 20000)}
    r = run(
        rows,
        sig({"005930.KS": [1, 1, 0, 1, 1], "058470.KQ": [1, 0, 1, 1, 0]}),
        costs,
        params=BacktestParams(per_trade_budget=D("3000000"), max_symbols=2),
    )
    for row in r.equity.itertuples():
        assert row.cash >= 0
        assert row.equity == row.cash + row.holdings_value


def test_buy_and_hold_baseline_same_costs(costs):
    rows = {**flat("005930.KS", 10000), **flat("058470.KQ", 20000)}
    r = run(rows, sig({"005930.KS": [0] * 5, "058470.KQ": [0] * 5}), costs)
    b = r.baseline
    buys = [o for o in b.orders if o["status"] == "filled"]
    assert [(o["date"], o["symbol"]) for o in buys] == [
        (date(2025, 6, 4), "005930.KS"),
        (date(2025, 6, 4), "058470.KQ"),
    ]
    assert buys[0]["qty"] == 499 and buys[1]["qty"] == 249  # 각 500만(비용 포함) 안의 최대 수량
    assert buys[0]["fee"] == (buys[0]["amount"] * costs.commission_rate).to_integral_value(rounding="ROUND_DOWN")
    assert r.metrics["baseline_buy_and_hold"]["trades"]["orders"]["filled"] == 2
