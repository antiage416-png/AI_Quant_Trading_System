"""코어 몫 설정과 금액 칸막이 (PRD §4.10 — 같은 계좌 안 가상 칸막이).

코어 현금 = 원금(capital_krw) − 코어 매수 체결액·수수료 + 코어 매도 체결액 − 수수료·세금.  orders 테이블(origin=rebalance)의
체결 기록에서 매번 다시 계산하므로 따로 저장하는 장부가 없다. 원금을 바꾸면 그만큼 입금·출금한 것과 같다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from ..backtest.costs import CostSettings, floor_won
from ..calendar import to_date
from ..config import CONFIG_DIR
from ..data.universe import STOCK_MAP
from ..engine.execution import REBALANCE, Account, OrderManager
from .weights import METHODS

ALLOWED_ENVIRONMENTS = ("mock", "paper")  # 실전(real)은 설정으로도 켤 수 없다
PERIODS = ("none", "monthly", "quarterly", "yearly")


class RebalanceConfigError(ValueError):
    pass


@dataclass(frozen=True)
class RebalanceConfig:
    capital_krw: float = 0
    environments: tuple[str, ...] = ALLOWED_ENVIRONMENTS
    symbols: tuple[str, ...] = ()
    method: str = "erc"
    lookback_days: int = 250
    invest_pct: float = 95.0
    max_weight_pct: float = 40.0
    band_pct: float = 2.0
    min_order_krw: float = 100_000
    auto_execute: bool = False
    proposal_valid_hours: float = 24
    cooldown_days: float = 5
    time: str = "monthly"
    drift_pct: float = 5.0  # 0 = 끔
    cashflow_min_krw: float = 300_000  # 0 = 끔

    def __post_init__(self):
        def need(ok: bool, msg: str) -> None:
            if not ok:
                raise RebalanceConfigError(f"config/rebalance.json: {msg}")

        need(self.capital_krw >= 0, "capital_krw 는 0 이상")
        need(set(self.environments) <= set(ALLOWED_ENVIRONMENTS), f"environments 는 {ALLOWED_ENVIRONMENTS} 만 가능")
        need(self.method in METHODS, f"method 는 {METHODS} 중 하나")
        need(len(set(self.symbols)) == len(self.symbols), "symbols 중복")
        unknown = [s for s in self.symbols if s not in STOCK_MAP]
        need(not unknown, f"유니버스에 없는 종목 {unknown}")
        need(self.capital_krw == 0 or len(self.symbols) >= 2, "symbols 는 2개 이상")
        need(self.lookback_days >= 60, "lookback_days 는 60 이상")
        need(0 <= self.invest_pct <= 100, "invest_pct 는 0~100")
        need(0 < self.max_weight_pct <= 100, "max_weight_pct 는 0 초과 100 이하")
        need(self.band_pct >= 0 and self.min_order_krw >= 0, "band_pct·min_order_krw 는 0 이상")
        need(self.proposal_valid_hours > 0 and self.cooldown_days >= 0, "proposal_valid_hours > 0, cooldown_days ≥ 0")
        need(self.time in PERIODS, f"triggers.time 은 {PERIODS} 중 하나")
        need(self.drift_pct >= 0 and self.cashflow_min_krw >= 0, "triggers 값은 0 이상")
        need(isinstance(self.auto_execute, bool), "auto_execute 는 true/false")

    def active(self, environment: str) -> bool:
        return self.capital_krw > 0 and environment in self.environments


def load_rebalance_config(path: Path | None = None) -> RebalanceConfig:
    p = path or CONFIG_DIR / "rebalance.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        data = {k: v for k, v in raw.items() if not k.startswith("_")}
        data.update(data.pop("triggers", {}))
        for k in ("symbols", "environments"):
            if k in data:
                data[k] = tuple(data[k])
        return RebalanceConfig(**data)
    except RebalanceConfigError:
        raise
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise RebalanceConfigError(f"리밸런싱 설정을 읽을 수 없습니다({p.name}): {exc}") from None


@dataclass
class Sleeve:
    """코어 몫의 현재 상태. 금액은 원."""

    capital: float
    cash: float  # 미체결 매수 대금을 빼기 전
    open_buy: float  # 코어의 미체결 매수 대금
    positions: dict[str, dict]
    values: dict[str, float]

    @property
    def nav(self) -> float:
        return self.cash + sum(self.values.values())

    def cash_for(self, origin: str, account_cash: float, total_open_buy: float) -> float:
        """그 몫이 지금 새 매수에 쓸 수 있는 현금."""
        free = account_cash - total_open_buy
        if origin == REBALANCE:
            return max(0.0, min(free, self.cash - self.open_buy))
        reserved = max(0.0, self.cash - self.open_buy)  # 코어가 아직 쓰지 않은 현금(미체결 매수는 free 에서 이미 뺐다)
        return max(0.0, free - reserved)

    def to_dict(self) -> dict:
        return {"capital": self.capital, "cash": round(self.cash, 2), "nav": round(self.nav, 2)}


def core_cash(orders: OrderManager, capital: float, costs: CostSettings) -> Decimal:
    cash = Decimal(str(capital))
    for o in orders.book.list():
        if o.origin != REBALANCE or o.filled_qty <= 0:
            continue
        amount = Decimal(str(o.avg_fill_price or o.limit_price or 0)) * o.filled_qty
        fee = floor_won(amount * costs.commission_rate)
        if o.side == "buy":
            cash -= amount + fee
        else:
            cash += amount - fee - floor_won(amount * costs.sell_tax_rate_for(o.symbol, to_date(o.day)))
    return cash


def build_sleeve(orders: OrderManager, cfg: RebalanceConfig, account: Account, costs: CostSettings) -> Sleeve:
    positions = orders.bot_positions(account, REBALANCE)
    return Sleeve(
        capital=float(cfg.capital_krw),
        cash=float(core_cash(orders, cfg.capital_krw, costs)),
        open_buy=sum(orders.open_buy_exposure(REBALANCE).values()),
        positions=positions,
        values={s: p["quantity"] * p["current_price"] for s, p in positions.items()},
    )


__all__ = ["RebalanceConfig", "RebalanceConfigError", "Sleeve", "build_sleeve", "core_cash", "load_rebalance_config"]
