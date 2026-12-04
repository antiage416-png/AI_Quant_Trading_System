# 출처: ai-quant-learning exercises/execution-day45/check_execution.py @ 56c6707
# 변경: sys.path 조작·ROOT 경로 제거(qts.backtest.costs 를 import), 한글 상태값을 영문 코드로,
#       1종목 가정을 종목·체결일 인자로 일반화(세율을 종목 시장·체결 연도로 선택). 판정 규칙은 그대로.
"""체결 규칙 (PRD F-B1, D4) — 신호는 t일 종가로 확정, t+1 거래일 시가에 체결.

- 시가 체결이 불가능하다고 **확인된** 경우(거래정지·시가 없음) → 주문 취소, 다음 날로 이월하지 않는다.
- 자료가 **확인되지 않은** 경우 → 취소로 숨기지 않고 계산을 중단한다(ValueError).
- 정상인데 가격이 0·결측·무한대 → 계산 중단.
- 체결된 경우에만 현금·수량·비용이 바뀐다.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from .costs import ZERO, CostSettings, fill_price, maximum_buy_quantity, trade_cost

# 시가 처리 가능 상태 — 거래정지 여부를 시가·거래량으로 추정하지 않고 호출자가 확인해서 넘긴다.
NORMAL = "normal"  # 정상
HALTED = "halted"  # 거래정지 확인
NO_OPEN = "no_open"  # 시가 체결 불가 확인
UNKNOWN = "unknown"  # 자료 미확인 → 계산 중단
AVAILABILITY = (NORMAL, HALTED, NO_OPEN, UNKNOWN)

SIGNALS = ("none", "golden_cross", "dead_cross")


def choose_action(previous_signal: str, shares: int) -> str:
    """전날 신호 + 현재 보유수량 → 이번 시가의 주문(buy/sell/none). 보유 중 추가 매수·미보유 매도는 없다."""
    if previous_signal not in SIGNALS:
        raise ValueError(f"확인할 수 없는 신호입니다: {previous_signal}")
    if previous_signal == "golden_cross" and shares == 0:
        return "buy"
    if previous_signal == "dead_cross" and shares > 0:
        return "sell"
    return "none"


def process_open(
    symbol: str,
    trade_date: date,
    action: str,
    cash: Decimal,
    shares: int,
    availability: str,
    base_open: Decimal | None,
    costs: CostSettings,
) -> dict:
    """한 종목·한 거래일의 시가 주문 처리. 처리 후 현금·수량과 체결 여부를 담은 기록을 돌려준다.

    action 은 buy(현금 전부로 비용 포함 최대 수량) / sell(전량) / none.
    """
    if not isinstance(cash, Decimal) or not cash.is_finite() or cash < 0:
        raise ValueError("현금이 잘못되었습니다.")
    if not isinstance(shares, int) or shares < 0:
        raise ValueError("보유수량이 잘못되었습니다.")
    if action not in ("buy", "sell", "none"):
        raise ValueError(f"알 수 없는 주문: {action}")
    if availability not in AVAILABILITY or availability == UNKNOWN:
        # 자료가 부족한 것과 체결 불가가 확인된 것은 다른 상황이다.
        raise ValueError(f"{symbol} {trade_date}: 자료가 확인되지 않아 계산을 중단합니다.")
    if availability == NORMAL and (not isinstance(base_open, Decimal) or not base_open.is_finite() or base_open <= 0):
        raise ValueError(f"{symbol} {trade_date}: 정상 상황의 기준 시가가 유효하지 않습니다.")

    record = {
        "symbol": symbol,
        "date": trade_date,
        "action": action,
        "status": "no_order",
        "reason": "신호와 보유상태에 따른 주문 없음",
        "filled": False,
        "quantity": 0,
        "price": None,
        "commission": ZERO,
        "tax": ZERO,
        "slippage_amount": ZERO,
        "cash_before": cash,
        "cash_after": cash,
        "shares_before": shares,
        "shares_after": shares,
    }
    if action == "none":
        return record
    if action == "sell" and shares == 0:
        raise ValueError("보유하지 않은 종목은 매도할 수 없습니다.")

    if availability != NORMAL:
        # 취소: 체결 기록을 만들지 않고 종료. 현금·수량·비용 불변, 재주문 대기 상태 없음.
        record.update(status="cancelled", reason=availability)
        return record

    if action == "buy":
        price = fill_price(base_open, "buy", costs.slippage_rate)
        quantity = maximum_buy_quantity(cash, price, costs.commission_rate)
        if quantity == 0:
            # 한 주도 살 수 없을 때 계산을 중단하는 원본(day45) 동작을 유지한다.
            raise ValueError(f"{symbol} {trade_date}: 비용을 포함해 한 주도 매수할 수 없습니다.")
    else:
        quantity = shares
    trade = trade_cost(symbol, trade_date, base_open, quantity, action, costs)
    change = quantity if action == "buy" else -quantity
    record.update(
        status="filled",
        reason="시가 전량 체결 가정",
        filled=True,
        quantity=quantity,
        price=trade["price"],
        commission=trade["fee"],
        tax=trade["tax"],
        slippage_amount=trade["slippage_amount"],
        cash_after=cash + trade["cash_change"],
        shares_after=shares + change,
    )
    return record
