"""포트폴리오 백테스트 엔진 v2 (PRD §4.4 F-B1~F-B6, 결함 #1·#2·#3 대체).

하루(거래일 d_i)의 처리 순서
  1. 시가: 전날(d_{i-1}) 종가에 계획한 주문 체결 — 매도 먼저(현금 확보), 그다음 매수(순위순).
     거래정지·시가 없음 → 그 주문만 취소(이월 없음). 다음 날 주문은 다음 날 신호로 새로 만든다.
  2. 종가: 평가·장부 검사(현금 ≥ 0, 현금 = 초기자본 + 체결 현금흐름 합, 자산 = 현금 + 평가액).
  3. 손절: 종가 ≤ 진입 체결가 × (1 − 손절%) 이면 다음 시가 청산 주문. 신호가 0→1 로 새로 바뀔 때까지 재진입 금지.
  4. 계획: 상태 신호(1=보유, 0=비보유)와 현재 보유를 비교해 다음 시가 주문을 만든다.

신호 표(signals)의 t일 값은 t일 종가까지의 정보로 정해진 값이어야 한다(접두사 불변, F-V1).
금액은 전부 Decimal. 비용은 config/costs.json 하나(편도 수수료·매도세 연도/시장별·슬리피지, 건별 원 미만 버림).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

import pandas as pd

from ..calendar import KrxCalendar, load_calendar
from ..data.panel import PricePanel
from ..risk.sizing import atr_series, size_buy
from .costs import CostSettings, fill_price, trade_cost
from .fills import HALTED, NO_OPEN
from .metrics import equity_metrics, trade_metrics

logger = logging.getLogger(__name__)

ENGINE_VERSION = "qts-2"  # qts-2: ATR 룰 사이징(F-R1)
ZERO = Decimal("0")
HUNDRED = Decimal("100")


class DataMissingError(ValueError):
    """계산 구간에 필요한 자료가 없거나 확인되지 않음 → 추정하지 않고 계산 중단(day45 규칙)."""


class LedgerError(AssertionError):
    """장부 일관성 위반(현금 음수, 현금흐름 불일치, 자산 ≠ 현금 + 평가액)."""


def _dec(value) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


@dataclass(frozen=True)
class BacktestParams:
    initial_capital: Decimal = Decimal("10000000")
    per_trade_budget: Decimal = Decimal("1000000")  # 1회 매수 예산(비용 포함)
    max_position_pct: Decimal = Decimal("30")  # 종목 비중 상한(직전 종가 기준 자산 대비 %)
    max_symbols: int = 5
    stop_loss_pct: Decimal | None = None
    risk_per_trade_pct: Decimal | None = None  # ATR 룰(F-R1). None = 쓰지 않음
    atr_mult: Decimal = Decimal("2")

    @classmethod
    def from_settings(cls, settings, spec: dict | None = None) -> BacktestParams:
        spec = spec or {}
        sizing = spec.get("position_sizing") or {}
        stops = spec.get("stops") or {}
        sl = stops.get("stop_loss_pct")
        risk = sizing.get("risk_per_trade_pct", settings.risk_per_trade_pct)
        return cls(
            initial_capital=_dec(settings.initial_capital),
            per_trade_budget=_dec(settings.per_trade_budget),
            max_position_pct=_dec(settings.risk_max_position_pct),
            max_symbols=int(sizing.get("max_symbols") or 5),
            stop_loss_pct=_dec(sl) if sl not in (None, 0, "") else None,
            risk_per_trade_pct=_dec(risk) if risk else None,
            atr_mult=_dec(sizing.get("atr_mult") or settings.risk_atr_mult),
        )

    def to_dict(self) -> dict:
        return {
            "initial_capital": str(self.initial_capital),
            "per_trade_budget": str(self.per_trade_budget),
            "max_position_pct": str(self.max_position_pct),
            "max_symbols": self.max_symbols,
            "stop_loss_pct": None if self.stop_loss_pct is None else str(self.stop_loss_pct),
            "risk_per_trade_pct": None if self.risk_per_trade_pct is None else str(self.risk_per_trade_pct),
            "atr_mult": str(self.atr_mult),
        }


@dataclass
class BacktestResult:
    start: date
    end: date
    symbols: list[str]
    params: BacktestParams
    equity: pd.DataFrame  # date, cash, holdings_value, equity, positions
    orders: list[dict]  # 모든 주문(filled / cancelled / skipped)
    round_trips: list[dict]  # 청산까지 끝난 거래
    open_positions: list[dict]
    metrics: dict
    warnings: list[str] = field(default_factory=list)
    baseline: BacktestResult | None = None


# ── 입력 검사 ───────────────────────────────────────────────────────────
def _check_inputs(signals: pd.DataFrame, prices: PricePanel, days: list[date]) -> list[str]:
    symbols = list(signals.columns)
    if not symbols:
        raise ValueError("신호 표에 종목이 없습니다.")
    missing_symbols = [s for s in symbols if s not in prices.symbols]
    if missing_symbols:
        raise DataMissingError(f"시세 패널에 없는 종목: {missing_symbols}")
    if not days:
        raise ValueError("계산 구간에 거래일이 없습니다.")
    lo, hi = pd.Timestamp(days[0]), pd.Timestamp(days[-1])

    in_range = prices.close.index[(prices.close.index >= lo) & (prices.close.index <= hi)]
    got = {ts.date() for ts in in_range}
    expected = set(days)
    if got - expected:
        raise DataMissingError(f"거래일이 아닌 날짜의 시세: {sorted(d.isoformat() for d in got - expected)[:5]}")
    if expected - got:
        raise DataMissingError(f"시세 누락 거래일: {sorted(d.isoformat() for d in expected - got)[:5]}")

    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    close = prices.close.loc[idx, symbols]
    bad = close.isna() | close.le(0)
    if bad.to_numpy().any():
        sym = close.columns[bad.any(axis=0)][0]
        d = close.index[bad[sym]][0].date()
        raise DataMissingError(f"{sym} {d}: 종가 결측 또는 0 이하 — 자료 미확인으로 계산 중단")

    sig_idx = signals.index
    if not sig_idx.is_monotonic_increasing or sig_idx.has_duplicates:
        raise ValueError("신호 표 날짜는 중복 없이 시간순이어야 합니다.")
    missing_sig = [d for d in idx if d not in sig_idx]
    if missing_sig:
        raise DataMissingError(f"신호 누락 거래일: {[d.date().isoformat() for d in missing_sig[:5]]}")
    sig = signals.loc[idx, symbols]
    if sig.isna().to_numpy().any() or not sig.isin([0, 1]).to_numpy().all():
        raise ValueError("상태 신호는 계산 구간에서 0 또는 1 이어야 합니다.")
    return symbols


# ── 엔진 ────────────────────────────────────────────────────────────────
def run_backtest(
    signals: pd.DataFrame,
    prices: PricePanel,
    spec: dict | None,
    costs: CostSettings,
    start,
    end,
    *,
    params: BacktestParams | None = None,
    calendar: KrxCalendar | None = None,
    scores: pd.DataFrame | None = None,
    qty_scale: pd.DataFrame | None = None,
    baseline: bool = True,
) -> BacktestResult:
    """상태 신호(날짜×종목 0/1)와 OHLCV 패널로 [start, end] 거래일을 시뮬레이션한다.

    scores 를 주면 같은 날 매수 후보를 점수 높은 순으로 고른다(동점·NaN 은 열 순서). 없으면 열 순서.
    qty_scale 을 주면 매수 수량 = 정수(계산 수량 × 그날 계수) (ML weight 모드, PRD §4.3: 0.5 + 0.5·score).
    계수는 신호일(t) 값이며 0~1 로 자르고, 결측이면 1(가중 없음).
    baseline=True 면 같은 종목·같은 비용의 동일가중 Buy&Hold 도 함께 계산한다(F-B6).
    """
    params = params or BacktestParams()
    calendar = calendar or load_calendar()
    days = calendar.trading_days(start, end)
    symbols = _check_inputs(signals, prices, days)
    warnings = []
    unverified = sorted({d.year for d in days} & set(calendar.unverified_years))
    if unverified:
        warnings.append(f"휴장일 미확인 연도 포함: {unverified}")

    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    open_ = prices.open.loc[idx, symbols].to_numpy()
    close_ = prices.close.loc[idx, symbols].to_numpy()
    halted_ = prices.halted.loc[idx, symbols].to_numpy()
    state_ = signals.loc[idx, symbols].to_numpy()
    score_ = scores.loc[idx, symbols].to_numpy() if scores is not None else None
    scale_ = qty_scale.loc[idx, symbols].to_numpy() if qty_scale is not None else None
    atr_ = None
    if params.risk_per_trade_pct is not None:  # 신호일(t) 종가까지의 Wilder ATR
        atr_df = pd.DataFrame({s: atr_series(prices.high[s], prices.low[s], prices.close[s]) for s in symbols})
        atr_ = atr_df.loc[idx, symbols].to_numpy()
    close_dec = [[_dec(close_[i][j]) for j in range(len(symbols))] for i in range(len(days))]

    cash = params.initial_capital
    flow = ZERO  # 체결 현금흐름 합(장부 대조용)
    positions: dict[int, dict] = {}  # 종목 열 번호 → 보유
    blocked: set[int] = set()  # 손절 후 재진입 대기
    pending: list[dict] = []  # 다음 시가에 낼 주문
    orders: list[dict] = []
    trips: list[dict] = []
    rows = []
    traded = ZERO
    prev_equity = params.initial_capital

    for i, d in enumerate(days):
        # 1. 시가 체결 — 매도 먼저, 그다음 매수
        for order in sorted(pending, key=lambda o: 0 if o["side"] == "sell" else 1):
            j = order["j"]
            sym = symbols[j]
            rec = {
                "date": d,
                "signal_date": order["signal_date"],
                "symbol": sym,
                "side": order["side"],
                "reason": order["reason"],
            }
            raw_open = open_[i][j]
            if halted_[i][j]:
                orders.append({**rec, "status": "cancelled", "note": HALTED})
                continue
            if pd.isna(raw_open) or raw_open <= 0:
                orders.append({**rec, "status": "cancelled", "note": NO_OPEN})
                continue
            base = _dec(raw_open)
            if order["side"] == "sell":
                pos = positions.pop(j)
                t = trade_cost(sym, d, base, pos["qty"], "sell", costs)
                cash += t["cash_change"]
                flow += t["cash_change"]
                traded += t["amount"]
                orders.append(
                    {**rec, "status": "filled", "qty": pos["qty"], "base_price": base, **_money(t), "cash_after": cash}
                )
                proceeds = t["cash_change"]
                pnl = proceeds - pos["cost"]
                trips.append(
                    {
                        "symbol": sym,
                        "entry_date": pos["date"],
                        "exit_date": d,
                        "qty": pos["qty"],
                        "entry_price": pos["price"],
                        "exit_price": t["price"],
                        "buy_fee": pos["fee"],
                        "sell_fee": t["fee"],
                        "tax": t["tax"],
                        "slippage": pos["slippage"] + t["slippage_amount"],
                        "pnl": pnl,
                        "return_pct": (pnl / pos["cost"] * HUNDRED).quantize(Decimal("0.000001")),
                        "holding_days": i - pos["i"],
                        "exit_reason": order["reason"],
                    }
                )
            else:
                if len(positions) >= params.max_symbols:
                    orders.append({**rec, "status": "skipped", "note": "max_symbols"})
                    continue
                price = fill_price(base, "buy", costs.slippage_rate)
                if params.risk_per_trade_pct is not None and order["atr"] is None:
                    orders.append({**rec, "status": "skipped", "note": "atr_unavailable"})
                    continue
                qty = size_buy(
                    price=price,
                    equity=order["equity"],
                    budget=params.per_trade_budget,
                    cash=cash,
                    max_position_pct=params.max_position_pct,
                    risk_pct=params.risk_per_trade_pct,
                    atr=order["atr"],
                    atr_mult=params.atr_mult,
                    commission_rate=costs.commission_rate,
                    scale=order["scale"],
                ).final
                if qty <= 0:
                    orders.append({**rec, "status": "skipped", "note": "insufficient_cash_or_cap"})
                    continue
                t = trade_cost(sym, d, base, qty, "buy", costs)
                cash += t["cash_change"]
                flow += t["cash_change"]
                traded += t["amount"]
                if cash < 0:
                    raise LedgerError(f"{d} {sym}: 매수 후 현금 음수 {cash}")
                positions[j] = {
                    "qty": qty,
                    "price": t["price"],
                    "fee": t["fee"],
                    "slippage": t["slippage_amount"],
                    "cost": -t["cash_change"],
                    "date": d,
                    "i": i,
                }
                orders.append(
                    {**rec, "status": "filled", "qty": qty, "base_price": base, **_money(t), "cash_after": cash}
                )
        pending = []

        # 2. 종가 평가·장부 검사
        values = [positions[j]["qty"] * close_dec[i][j] for j in sorted(positions)]
        holdings = sum(values, ZERO)
        equity = cash + holdings
        if cash < 0:
            raise LedgerError(f"{d}: 현금 음수 {cash}")
        if cash != params.initial_capital + flow:
            raise LedgerError(f"{d}: 현금 {cash} ≠ 초기자본 + 체결 현금흐름 {params.initial_capital + flow}")
        if equity - holdings != cash or any(v < 0 for v in values):
            raise LedgerError(f"{d}: 자산 ≠ 현금 + 평가액")
        rows.append((d, cash, holdings, equity, len(positions)))
        prev_equity = equity

        if i == len(days) - 1:
            break  # 마지막 날 신호는 구간 밖에서 체결되므로 주문을 만들지 않는다

        # 3·4. 다음 시가 주문 계획
        sells = []
        for j, pos in positions.items():
            want = int(state_[i][j])
            if params.stop_loss_pct is not None and close_dec[i][j] <= pos["price"] * (
                1 - params.stop_loss_pct / HUNDRED
            ):
                sells.append({"j": j, "side": "sell", "reason": "stop_loss", "signal_date": d})
                if want == 1:
                    blocked.add(j)
            elif want == 0:
                sells.append({"j": j, "side": "sell", "reason": "signal_exit", "signal_date": d})
        for j in list(blocked):
            if int(state_[i][j]) == 0:
                blocked.discard(j)  # 신호가 0 으로 돌아왔으니 다음 0→1 에서 재진입 가능
        candidates = [
            j for j in range(len(symbols)) if int(state_[i][j]) == 1 and j not in positions and j not in blocked
        ]
        if score_ is not None:
            candidates.sort(key=lambda j: (pd.isna(score_[i][j]), -(0.0 if pd.isna(score_[i][j]) else score_[i][j]), j))
        slots = params.max_symbols - (len(positions) - len(sells))
        buys = [
            {
                "j": j,
                "side": "buy",
                "reason": "signal_entry",
                "signal_date": d,
                "equity": prev_equity,
                "scale": _scale(scale_, i, j),
                "atr": _atr(atr_, i, j),
            }
            for j in candidates[: max(0, slots)]
        ]
        pending = sells + buys

    equity_df = pd.DataFrame(rows, columns=["date", "cash", "holdings_value", "equity", "positions"])
    open_positions = [
        {"symbol": symbols[j], "qty": p["qty"], "entry_date": p["date"], "entry_price": p["price"]}
        for j, p in sorted(positions.items())
    ]
    metrics = {
        "engine": ENGINE_VERSION,
        "period": {"start": days[0].isoformat(), "end": days[-1].isoformat(), "bars": len(days)},
        "final_equity": format(equity_df["equity"].iloc[-1], "f"),  # 정확한 Decimal 값
        "equity": equity_metrics(equity_df, params.initial_capital, traded),
        "trades": trade_metrics(trips, len(open_positions), orders),
    }
    result = BacktestResult(
        start=days[0],
        end=days[-1],
        symbols=symbols,
        params=params,
        equity=equity_df,
        orders=orders,
        round_trips=trips,
        open_positions=open_positions,
        metrics=metrics,
        warnings=warnings,
    )
    if baseline:
        result.baseline = buy_and_hold(prices, symbols, costs, days[0], days[-1], params, calendar)
        result.metrics["baseline_buy_and_hold"] = {
            "final_equity": result.baseline.metrics["final_equity"],
            "equity": result.baseline.metrics["equity"],
            "trades": result.baseline.metrics["trades"],
        }
    return result


def _scale(scale_, i: int, j: int) -> Decimal | None:
    if scale_ is None:
        return None
    v = scale_[i][j]
    if pd.isna(v):
        return None
    return Decimal(str(round(min(1.0, max(0.0, float(v))), 6)))


def _atr(atr_, i: int, j: int) -> Decimal | None:
    if atr_ is None or pd.isna(atr_[i][j]) or atr_[i][j] <= 0:
        return None
    return Decimal(str(round(float(atr_[i][j]), 6)))


def _money(t: dict) -> dict:
    return {
        "fill_price": t["price"],
        "amount": t["amount"],
        "fee": t["fee"],
        "tax": t["tax"],
        "slippage": t["slippage_amount"],
        "cash_change": t["cash_change"],
    }


def buy_and_hold(
    prices: PricePanel,
    symbols: list[str],
    costs: CostSettings,
    start,
    end,
    params: BacktestParams,
    calendar: KrxCalendar,
) -> BacktestResult:
    """동일가중 Buy&Hold 기준선(F-B6): 첫날 신호 1 → 둘째 거래일 시가에 종목마다 초기자본/N 으로 매수 후 보유.
    전략과 같은 체결 규칙·비용을 쓴다(거래정지로 취소되면 다음 날 다시 시도)."""
    days = calendar.trading_days(start, end)
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    ones = pd.DataFrame(1, index=idx, columns=symbols, dtype="int64")
    n = len(symbols)
    bh_params = BacktestParams(
        initial_capital=params.initial_capital,
        per_trade_budget=(params.initial_capital / n),
        max_position_pct=HUNDRED,
        max_symbols=n,
        stop_loss_pct=None,
    )
    return run_backtest(ones, prices, None, costs, start, end, params=bh_params, calendar=calendar, baseline=False)
