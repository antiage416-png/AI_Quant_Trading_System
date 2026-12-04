# 출처: ai-quant-learning exercises/costs-day44/check_costs.py @ 56c6707
# 변경: 설정 파일을 config/costs.json(PRD F-B2 형식)으로, 매도세율을 연도·시장별 표로(D8),
#       1종목(005930) 가정을 종목·체결일 인자로 일반화. 계산식(Decimal, 건별 원 미만 버림)은 그대로.
"""거래 비용 — 수수료·매도세·슬리피지 (Decimal).

규칙 (PRD F-B2·F-B3)
  - 모든 비율은 **편도**. 수수료는 매수·매도 각각, 매도세는 매도에만 부과.
  - 슬리피지: 매수 체결가 = 기준가 × (1 + s), 매도 체결가 = 기준가 × (1 − s). 현금에서 따로 빼지 않는다
    (체결가에 이미 들어 있음). slippage_amount 는 설명용.
  - 수수료·세금은 체결 건마다 각각 1원 미만 버림. 체결가·현금은 소수 허용.
  - 매수 수량 = 비용 포함 최대 정수 수량.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from ..config import CONFIG_DIR
from ..data.universe import market_of

ZERO = Decimal("0")
ONE = Decimal("1")
BPS = Decimal("10000")
SIDES = ("buy", "sell")


@dataclass(frozen=True)
class CostSettings:
    commission_rate: Decimal
    slippage_rate: Decimal
    sell_tax_by_year: dict[int, dict[str, Decimal]] = field(default_factory=dict)
    rounding: str = "floor_won_per_fill"
    broker: str = ""

    def sell_tax_rate(self, year: int, market: str) -> Decimal:
        """연도·시장별 매도세율. 표에 없는 연도·시장이면 추정하지 않고 오류."""
        try:
            return self.sell_tax_by_year[int(year)][market]
        except KeyError:
            raise ValueError(f"매도세율 미등록: {year}년 {market} — config/costs.json sell_tax_by_year 확인") from None

    def sell_tax_rate_for(self, symbol: str, trade_date: date) -> Decimal:
        return self.sell_tax_rate(trade_date.year, market_of(symbol))


def _rate(value, name: str) -> Decimal:
    d = value if isinstance(value, Decimal) else Decimal(str(value))
    if not d.is_finite() or not ZERO <= d < ONE:
        raise ValueError(f"비용률 범위가 잘못되었습니다: {name}={value}")
    return d


def load_costs(path: Path | None = None) -> CostSettings:
    """config/costs.json → CostSettings. 숫자는 문자열 그대로 Decimal 로 읽는다(부동소수 오차 없음)."""
    path = Path(path) if path else CONFIG_DIR / "costs.json"
    raw = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal, parse_int=Decimal)
    if raw.get("rounding") != "floor_won_per_fill":
        raise ValueError(f"지원하지 않는 rounding: {raw.get('rounding')}")
    taxes: dict[int, dict[str, Decimal]] = {}
    for year, table in (raw.get("sell_tax_by_year") or {}).items():
        taxes[int(year)] = {market: _rate(rate, f"sell_tax_by_year.{year}.{market}") for market, rate in table.items()}
    if not taxes:
        raise ValueError("sell_tax_by_year 가 비어 있습니다.")
    return CostSettings(
        commission_rate=_rate(raw["commission_rate"], "commission_rate"),
        slippage_rate=_rate(Decimal(raw["slippage_bps"]) / BPS, "slippage_bps"),
        sell_tax_by_year=taxes,
        rounding=raw["rounding"],
        broker=str(raw.get("broker") or ""),
    )


def floor_won(value: Decimal) -> Decimal:
    """양수인 수수료·세금에서 1원 미만을 버린다."""
    return value.quantize(ONE, rounding=ROUND_DOWN)


def fill_price(base_price: Decimal, side: str, slippage_rate: Decimal) -> Decimal:
    """기준가에 불리한 방향으로 슬리피지를 반영한 체결가."""
    if side not in SIDES:
        raise ValueError("side 는 buy 또는 sell 이어야 합니다.")
    direction = ONE if side == "buy" else -ONE
    return base_price * (ONE + direction * slippage_rate)


def maximum_buy_quantity(cash: Decimal, price: Decimal, rate: Decimal) -> int:
    """가격(슬리피지 반영 후)·수수료율로 현금 안에서 살 수 있는 최대 정수 수량.

    반환한 수량보다 한 주 더 사면 (체결금액 + 버림 수수료) 가 현금을 넘는다.
    """
    if cash < 0 or price <= 0:
        raise ValueError("현금은 음수가 아니어야 하고 가격은 양수여야 합니다.")
    quantity = int(cash // price)
    while quantity > 0:
        amount = price * quantity
        if amount + floor_won(amount * rate) <= cash:
            return quantity
        quantity -= 1
    return 0


def calculate_trade(
    base_price: Decimal, quantity: int, side: str, costs: CostSettings, sell_tax_rate: Decimal | None = None
) -> dict:
    """기준가·수량·방향 → 체결가·체결금액·수수료·세금·슬리피지 환산액·현금 변화.

    매도는 sell_tax_rate 가 필요하다(costs.sell_tax_rate_for(symbol, date) 로 구한다).
    """
    if side not in SIDES:
        raise ValueError("side 는 buy 또는 sell 이어야 합니다.")
    if not isinstance(base_price, Decimal) or not base_price.is_finite() or base_price <= 0:
        raise ValueError("가격은 유한한 양수 Decimal 이어야 합니다.")
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 0:
        raise ValueError("수량은 음수가 아닌 정수여야 합니다.")
    if side == "sell" and sell_tax_rate is None:
        raise ValueError("매도에는 sell_tax_rate 가 필요합니다.")
    price = fill_price(base_price, side, costs.slippage_rate)
    amount = price * quantity
    fee = floor_won(amount * costs.commission_rate)
    tax = floor_won(amount * sell_tax_rate) if side == "sell" else ZERO
    cash_change = -amount - fee if side == "buy" else amount - fee - tax
    return {
        "price": price,
        "amount": amount,
        "fee": fee,
        "tax": tax,
        "slippage_amount": abs(price - base_price) * quantity,
        "cash_change": cash_change,
    }


def trade_cost(
    symbol: str, trade_date: date, base_price: Decimal, quantity: int, side: str, costs: CostSettings
) -> dict:
    """종목·체결일로 세율을 골라 calculate_trade 를 부른다(다종목용)."""
    tax = costs.sell_tax_rate_for(symbol, trade_date) if side == "sell" else None
    return calculate_trade(base_price, quantity, side, costs, tax)
