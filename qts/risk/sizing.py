# 출처: investment-analysis app/src/RiskManager.py position_size @ 12f423d (ATR 1% 룰)
# 변경: ATR 을 단순이동평균 대신 Wilder 평활로, ATR 하나가 아니라 네 상한의 최소값으로(PRD F-R1), Decimal 계산.
"""매수 수량 (PRD F-R1) — 백테스트 엔진과 운영 사이클이 같은 함수를 쓴다.

  수량 = 정수( min(ATR 룰, 종목 비중 상한, 1회 예산, 현금) × ML 계수 )

ATR 룰     총자산 × risk_pct% ÷ (ATR × atr_mult). "손절 폭 atr_mult·ATR 만큼 빠져도 자산의 risk_pct% 만 잃는" 수량
비중 상한  (총자산 × max_position_pct% − 이미 가진 평가액) ÷ 가격
1회 예산   예산 안에서 수수료 포함 최대 정수 수량
현금       현금 안에서 수수료 포함 최대 정수 수량
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from ..backtest.costs import maximum_buy_quantity
from ..features.formula import ta

ZERO = Decimal("0")
HUNDRED = Decimal("100")
ATR_PERIOD = 14


def _dec(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


@dataclass(frozen=True)
class Sizing:
    atr_rule: int | None  # None = 이 제약을 쓰지 않음
    weight_cap: int | None
    budget_qty: int
    cash_cap: int | None
    final: int
    binding: str  # 수량을 정한 상한: atr_rule | weight_cap | budget_qty | cash_cap
    atr: float | None = None

    def to_dict(self) -> dict:
        return {
            "atr_rule": self.atr_rule,
            "weight_cap": self.weight_cap,
            "budget_qty": self.budget_qty,
            "cash_cap": self.cash_cap,
            "atr": self.atr,
            "binding": self.binding,
        }


def atr_quantity(equity, atr, risk_pct, atr_mult) -> int:
    per_share = _dec(atr) * _dec(atr_mult)
    if per_share <= 0:
        raise ValueError("ATR 은 양수여야 합니다.")
    return max(0, int(_dec(equity) * _dec(risk_pct) / HUNDRED // per_share))


def size_buy(
    *,
    price,
    equity,
    budget,
    cash=None,
    max_position_pct=None,
    held_value=0,
    risk_pct=None,
    atr=None,
    atr_mult=2,
    commission_rate=ZERO,
    scale=None,
) -> Sizing:
    """cash=None 이면 현금 제약 없음, max_position_pct 0/None 이면 비중 제약 없음, risk_pct 0/None 이면 ATR 룰 없음.

    risk_pct 를 주면 atr 가 필요하다(없으면 ValueError — 위험을 모르는 종목을 추정해서 사지 않는다).
    """
    price, equity, rate = _dec(price), _dec(equity), _dec(commission_rate)
    if price <= 0:
        raise ValueError("가격은 양수여야 합니다.")
    caps: dict[str, int | None] = {"atr_rule": None, "weight_cap": None, "budget_qty": None, "cash_cap": None}
    if risk_pct:
        if atr is None:
            raise ValueError("ATR 을 계산할 수 없습니다.")
        caps["atr_rule"] = atr_quantity(equity, atr, risk_pct, atr_mult)
    if max_position_pct:
        caps["weight_cap"] = max(0, int((equity * _dec(max_position_pct) / HUNDRED - _dec(held_value)) // price))
    caps["budget_qty"] = maximum_buy_quantity(max(ZERO, _dec(budget)), price, rate)
    if cash is not None:
        caps["cash_cap"] = maximum_buy_quantity(max(ZERO, _dec(cash)), price, rate)
    used = {k: v for k, v in caps.items() if v is not None}
    binding = min(used, key=lambda k: used[k])
    final = used[binding] if scale is None else int(used[binding] * _dec(scale))
    return Sizing(**caps, final=final, binding=binding, atr=None if atr is None else float(atr))


def atr_series(high: pd.Series, low: pd.Series, close: pd.Series, n: int = ATR_PERIOD) -> pd.Series:
    """Wilder ATR. 종가가 있는 행만으로 계산해 원래 날짜에 맞춘다(접두사 불변: t일 값은 t일까지만 사용)."""
    ok = close.notna()
    return ta.atr(high[ok], low[ok], close[ok], n).reindex(close.index)


def atr_from_candles(rows: list[dict], n: int = ATR_PERIOD) -> float | None:
    """일봉 목록의 마지막 봉 Wilder ATR. 봉이 모자라거나 값이 없으면 None."""
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["high", "low", "close"]).astype("float64")
    v = atr_series(df["high"], df["low"], df["close"], n).iloc[-1]
    return None if pd.isna(v) or v <= 0 else float(v)


__all__ = ["ATR_PERIOD", "Sizing", "atr_from_candles", "atr_quantity", "atr_series", "size_buy"]
