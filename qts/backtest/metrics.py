"""성과 지표 두 묶음 (PRD F-B5) — 일별 자산 기준과 거래(왕복) 단위를 따로 계산한다.

정의 (지표 이름은 investment-analysis Backtest.calc_metrics 를 참고했고, 계산은 새로 작성)
  일별 자산: 수익률 r_t = E_t / E_{t-1} − 1 (E_{-1} = 초기자본), 연 252거래일, 무위험수익률 0.
    cagr              (E_end / 초기자본)^(252/봉수) − 1
    ann_vol           표준편차(r, ddof=1) × √252
    sharpe            평균(r) / 표준편차(r) × √252
    sortino           평균(r) / √평균(min(r,0)²) × √252
    mdd               min(E_t / 직전 최고 − 1). 최고점에는 초기자본도 포함
    mdd_recovery_days 최저점 → 직전 최고 회복까지 거래일 수(회복 못 하면 None)
    exposure          평균(평가액 / 자산)
    time_in_market    보유 종목이 1개 이상인 날의 비율
    annual_turnover   (매수+매도 체결금액 / 2) / 평균 자산 / 연수
  거래 단위(청산까지 끝난 왕복): pnl = 매도 순입금 − (매수 체결금액 + 매수 수수료). 비용·세금 모두 반영.
    win_rate, payoff_ratio(평균 이익 / |평균 손실|), profit_factor(이익 합 / |손실 합|),
    avg_holding_days(체결일 기준 거래일 수), avg_cost_per_trade(수수료+세금), avg_slippage_per_trade
비율은 소수(0.05 = 5%)로 저장한다. 금액은 원 단위 문자열(Decimal)로 저장해 재현성을 지킨다.
"""

from __future__ import annotations

import math
from decimal import Decimal

import pandas as pd

TRADING_DAYS = 252
_ROUND = 10


def _r(x: float | None) -> float | None:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), _ROUND)


def equity_metrics(equity_df: pd.DataFrame, initial: Decimal, traded_amount: Decimal) -> dict:
    eq = [float(v) for v in equity_df["equity"]]
    hold = [float(v) for v in equity_df["holdings_value"]]
    dates = list(equity_df["date"])
    n = len(eq)
    init = float(initial)
    prev = [init, *eq[:-1]]
    rets = [e / p - 1 for e, p in zip(eq, prev, strict=True)]
    years = n / TRADING_DAYS
    mean = sum(rets) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rets) / (n - 1)) if n > 1 else 0.0
    downside = math.sqrt(sum(min(r, 0.0) ** 2 for r in rets) / n)

    # MDD 와 회복 기간
    peak, peak_i = init, -1
    mdd, mdd_peak_i, mdd_trough_i, mdd_peak_val = 0.0, -1, -1, init
    for i, e in enumerate(eq):
        if e > peak:
            peak, peak_i = e, i
        dd = e / peak - 1
        if dd < mdd:
            mdd, mdd_peak_i, mdd_trough_i, mdd_peak_val = dd, peak_i, i, peak
    recovery_i = None
    if mdd_trough_i >= 0:
        recovery_i = next((k for k in range(mdd_trough_i + 1, n) if eq[k] >= mdd_peak_val), None)

    def day(i):
        return None if i is None or i < 0 else dates[i].isoformat()

    return {
        "total_return": _r(eq[-1] / init - 1),
        "cagr": _r((eq[-1] / init) ** (1 / years) - 1 if eq[-1] > 0 else -1.0),
        "ann_vol": _r(std * math.sqrt(TRADING_DAYS)),
        "sharpe": _r(mean / std * math.sqrt(TRADING_DAYS)) if std > 0 else None,
        "sortino": _r(mean / downside * math.sqrt(TRADING_DAYS)) if downside > 0 else None,
        "mdd": _r(mdd),
        "mdd_peak_date": day(mdd_peak_i) if mdd_trough_i >= 0 else None,
        "mdd_trough_date": day(mdd_trough_i),
        "mdd_recovery_date": day(recovery_i),
        "mdd_recovery_days": (recovery_i - mdd_trough_i) if recovery_i is not None else None,
        "exposure": _r(sum(h / e for h, e in zip(hold, eq, strict=True)) / n),
        "time_in_market": _r(sum(1 for h in hold if h > 0) / n),
        "annual_turnover": _r(float(traded_amount) / 2 / (sum(eq) / n) / years),
        "bars": n,
    }


def _won(x: Decimal) -> str:
    return str(x.quantize(Decimal("0.01")))


def trade_metrics(trips: list[dict], open_count: int, orders: list[dict]) -> dict:
    n = len(trips)
    status = {s: sum(1 for o in orders if o["status"] == s) for s in ("filled", "cancelled", "skipped")}
    base = {"trades": n, "open_positions": open_count, "orders": status}
    if n == 0:
        return {
            **base,
            "win_rate": None,
            "payoff_ratio": None,
            "profit_factor": None,
            "avg_holding_days": None,
            "avg_cost_per_trade": None,
            "avg_slippage_per_trade": None,
            "total_costs": "0.00",
            "total_pnl": "0.00",
        }
    wins = [t["pnl"] for t in trips if t["pnl"] > 0]
    losses = [t["pnl"] for t in trips if t["pnl"] < 0]
    costs = [t["buy_fee"] + t["sell_fee"] + t["tax"] for t in trips]
    slip = [t["slippage"] for t in trips]
    avg_win = sum(wins, Decimal(0)) / len(wins) if wins else None
    avg_loss = sum(losses, Decimal(0)) / len(losses) if losses else None
    return {
        **base,
        "win_rate": _r(len(wins) / n),
        "payoff_ratio": _r(float(avg_win / -avg_loss)) if avg_win is not None and avg_loss is not None else None,
        "profit_factor": _r(float(sum(wins, Decimal(0)) / -sum(losses, Decimal(0)))) if losses else None,
        "avg_holding_days": _r(sum(t["holding_days"] for t in trips) / n),
        "avg_cost_per_trade": _won(sum(costs, Decimal(0)) / n),
        "avg_slippage_per_trade": _won(sum(slip, Decimal(0)) / n),
        "total_costs": _won(sum(costs, Decimal(0))),
        "total_pnl": _won(sum((t["pnl"] for t in trips), Decimal(0))),
    }
