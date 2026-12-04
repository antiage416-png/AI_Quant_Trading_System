"""백테스트 엔진 v2 손계산 대조 3건 + 비용 2배 과대 회귀 테스트.

기대값은 엔진 코드를 쓰지 않고 Decimal 로 직접 계산한 값이다(계산식은 각 테스트 주석).
비용: 수수료 0.0140527%(편도, 매수·매도 각각), 슬리피지 5bp(편도), 매도세 2025 0.15% / 2026 0.20%,
수수료·세금은 건별 원 미만 버림. 체결은 신호 다음 거래일 시가.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_DOWN, Decimal

import pandas as pd
import pytest

from qts.backtest.costs import load_costs
from qts.backtest.engine import BacktestParams, run_backtest
from qts.data.panel import panel_from_rows

D = Decimal


def signals(rows: dict[str, dict[str, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index))
    return df.sort_index().astype("int64")


def filled(result, side=None):
    return [o for o in result.orders if o["status"] == "filled" and (side is None or o["side"] == side)]


@pytest.fixture
def costs():
    return load_costs()


def test_case1_single_symbol_round_trip(costs):
    """day48 예시와 같은 숫자. 6/2 신호 1 → 6/4(6/3 휴장) 시가 55,100 매수, 6/5 신호 0 → 6/9 시가 53,300 매도.

    매수가 55,100×1.0005 = 55,127.55, 수량 181(182주면 1,000만 초과), 체결 9,978,086.55, 수수료 1,402 → 현금 20,511.45
    6/4 종가 55,900 평가 → 자산 10,138,411.45
    매도가 53,300×0.9995 = 53,273.35, 체결 9,642,476.35, 수수료 1,355, 세금(2025 0.15%) 14,463 → 현금 9,647,169.80
    """
    panel = panel_from_rows(
        {
            "005930.KS": {
                "2025-06-02": (55000, 55000),
                "2025-06-04": (55100, 55900),
                "2025-06-05": (55800, 54000),
                "2025-06-09": (53300, 53500),
            }
        }
    )
    sig = signals({"005930.KS": {"2025-06-02": 1, "2025-06-04": 1, "2025-06-05": 0, "2025-06-09": 0}})
    params = BacktestParams(per_trade_budget=D("10000000"), max_position_pct=D("100"), max_symbols=1)
    r = run_backtest(sig, panel, None, costs, "2025-06-02", "2025-06-09", params=params)

    buy, sell = filled(r, "buy")[0], filled(r, "sell")[0]
    assert (buy["date"], buy["qty"], buy["fill_price"], buy["fee"]) == (date(2025, 6, 4), 181, D("55127.55"), D("1402"))
    assert buy["cash_after"] == D("20511.45")
    eq = dict(zip(r.equity["date"], r.equity["equity"], strict=True))
    assert eq[date(2025, 6, 2)] == D("10000000")
    assert eq[date(2025, 6, 4)] == D("10138411.45")
    assert eq[date(2025, 6, 5)] == D("20511.45") + 181 * D("54000")
    assert (sell["date"], sell["fill_price"], sell["fee"], sell["tax"]) == (
        date(2025, 6, 9),
        D("53273.35"),
        D("1355"),
        D("14463"),
    )
    assert sell["cash_after"] == D("9647169.80")
    assert D(r.metrics["final_equity"]) == D("9647169.80")
    trip = r.round_trips[0]
    assert trip["pnl"] == D("-352830.20") and trip["holding_days"] == 2
    assert r.metrics["trades"]["trades"] == 1 and r.metrics["trades"]["total_costs"] == "17220.00"


def test_case2_two_symbols_held_together(costs):
    """6/2 두 종목 신호 1 → 6/4 시가 동시 매수(예산 500만·비중 50%), 6/5 시가 A 매도, 6/9 시가 B 매도.

    A(005930.KS, KOSPI): 55,127.55 × 90주 = 4,961,479.50, 수수료 697 → 현금 5,037,823.50
       (91주면 예산 500만 초과)
    B(058470.KQ, KOSDAQ): 100,050 × 49주 = 4,902,450, 수수료 688 → 현금 134,685.50
    6/4 종가 A 56,000·B 101,000 → 자산 134,685.50 + 5,040,000 + 4,949,000 = 10,123,685.50
    A 매도 53,973 × 90 = 4,857,570, 수수료 682, 세금 7,286 → 현금 4,984,287.50 (A 손익 −112,574.50)
    B 매도 97,951 × 49 = 4,799,599, 수수료 674, 세금 7,199 → 현금 9,776,013.50 (B 손익 −111,412)
    """
    panel = panel_from_rows(
        {
            "005930.KS": {
                "2025-06-02": (55000, 55000),
                "2025-06-04": (55100, 56000),
                "2025-06-05": (54000, 54500),
                "2025-06-09": (54400, 54600),
            },
            "058470.KQ": {
                "2025-06-02": (99000, 99000),
                "2025-06-04": (100000, 101000),
                "2025-06-05": (100500, 99500),
                "2025-06-09": (98000, 97000),
            },
        }
    )
    sig = signals(
        {
            "005930.KS": {"2025-06-02": 1, "2025-06-04": 0, "2025-06-05": 0, "2025-06-09": 0},
            "058470.KQ": {"2025-06-02": 1, "2025-06-04": 1, "2025-06-05": 0, "2025-06-09": 0},
        }
    )
    params = BacktestParams(per_trade_budget=D("5000000"), max_position_pct=D("50"), max_symbols=2)
    r = run_backtest(sig, panel, None, costs, "2025-06-02", "2025-06-09", params=params)

    a_buy, b_buy = filled(r, "buy")
    assert (a_buy["symbol"], a_buy["qty"], a_buy["fee"], a_buy["cash_after"]) == (
        "005930.KS",
        90,
        D("697"),
        D("5037823.50"),
    )
    assert (b_buy["symbol"], b_buy["qty"], b_buy["fee"], b_buy["cash_after"]) == (
        "058470.KQ",
        49,
        D("688"),
        D("134685.50"),
    )
    eq = dict(zip(r.equity["date"], r.equity["equity"], strict=True))
    assert eq[date(2025, 6, 4)] == D("10123685.50")
    assert r.equity["positions"].tolist() == [0, 2, 1, 0]
    a_sell, b_sell = filled(r, "sell")
    assert (a_sell["date"], a_sell["fee"], a_sell["tax"], a_sell["cash_after"]) == (
        date(2025, 6, 5),
        D("682"),
        D("7286"),
        D("4984287.50"),
    )
    assert (b_sell["date"], b_sell["fee"], b_sell["tax"], b_sell["cash_after"]) == (
        date(2025, 6, 9),
        D("674"),
        D("7199"),
        D("9776013.50"),
    )
    assert [t["pnl"] for t in r.round_trips] == [D("-112574.50"), D("-111412.00")]
    assert D(r.metrics["final_equity"]) == D("9776013.50")


def test_case3_sell_across_2025_2026_tax_boundary(costs):
    """12/26 신호 1 → 12/29 시가 60,000 매수, 12/30 신호 0 → 다음 거래일은 2026-01-02(12/31·1/1 휴장).

    매수 60,030 × 166주 = 9,964,980, 수수료 1,400 → 현금 33,620
    매도 61,000×0.9995 = 60,969.50 × 166 = 10,120,937, 수수료 1,422,
    세금은 **체결일 연도(2026) 0.20%** = 20,241 (2025 세율이면 15,181) → 현금 10,132,894
    """
    panel = panel_from_rows(
        {
            "005930.KS": {
                "2025-12-26": (59000, 59000),
                "2025-12-29": (60000, 60500),
                "2025-12-30": (60600, 60800),
                "2026-01-02": (61000, 61200),
            }
        }
    )
    sig = signals({"005930.KS": {"2025-12-26": 1, "2025-12-29": 1, "2025-12-30": 0, "2026-01-02": 0}})
    params = BacktestParams(per_trade_budget=D("10000000"), max_position_pct=D("100"), max_symbols=1)
    r = run_backtest(sig, panel, None, costs, "2025-12-26", "2026-01-02", params=params)

    assert list(r.equity["date"]) == [date(2025, 12, 26), date(2025, 12, 29), date(2025, 12, 30), date(2026, 1, 2)]
    buy, sell = filled(r, "buy")[0], filled(r, "sell")[0]
    assert (buy["qty"], buy["fee"], buy["cash_after"]) == (166, D("1400"), D("33620"))
    assert sell["date"] == date(2026, 1, 2)
    assert (sell["amount"], sell["fee"], sell["tax"]) == (D("10120937"), D("1422"), D("20241"))
    assert sell["tax"] != (sell["amount"] * D("0.0015")).quantize(D(1), rounding=ROUND_DOWN)
    assert D(r.metrics["final_equity"]) == D("10132894.00")
    assert not any("미확인" in w for w in r.warnings)  # 2026 휴장일은 KRX 발표로 확인됨(M3 후속)


def test_one_way_cost_equals_config_not_doubled(costs):
    """결함 #1 회귀: 편도 비용이 설정값 그대로여야 한다(local-py 는 '왕복' 값을 매수·매도에 각각 적용해 2배).

    매수 비용 = 버림(체결금액 × 수수료율), 슬리피지 = 기준가 × 5bp × 수량 — 한 번씩만.
    """
    panel = panel_from_rows(
        {
            "005930.KS": {
                "2025-06-02": (100000, 100000),
                "2025-06-04": (100000, 100000),
                "2025-06-05": (100000, 100000),
                "2025-06-09": (100000, 100000),
            }
        }
    )
    sig = signals({"005930.KS": {"2025-06-02": 1, "2025-06-04": 1, "2025-06-05": 0, "2025-06-09": 0}})
    params = BacktestParams(per_trade_budget=D("10000000"), max_position_pct=D("100"), max_symbols=1)
    r = run_backtest(sig, panel, None, costs, "2025-06-02", "2025-06-09", params=params, baseline=False)
    buy, sell = filled(r, "buy")[0], filled(r, "sell")[0]
    floor = lambda x: x.quantize(D(1), rounding=ROUND_DOWN)  # noqa: E731
    assert buy["fill_price"] == D("100000") * (1 + costs.slippage_rate)
    assert buy["fee"] == floor(buy["amount"] * costs.commission_rate)
    assert buy["slippage"] == D("100000") * costs.slippage_rate * buy["qty"]
    assert buy["tax"] == 0
    assert sell["fill_price"] == D("100000") * (1 - costs.slippage_rate)
    assert sell["fee"] == floor(sell["amount"] * costs.commission_rate)
    assert sell["tax"] == floor(sell["amount"] * D("0.0015"))
    # 가격 변동 0 인 왕복의 총손실 = 수수료×2 + 세금 + 슬리피지×2 (각각 정확히 한 번)
    q = buy["qty"]
    expected_loss = buy["fee"] + sell["fee"] + sell["tax"] + buy["slippage"] + sell["slippage"]
    assert D("10000000") - D(r.metrics["final_equity"]) == expected_loss
    notional = D("100000") * q
    assert expected_loss / notional < 2 * costs.commission_rate + D("0.0015") + 2 * costs.slippage_rate + D("0.00002")
