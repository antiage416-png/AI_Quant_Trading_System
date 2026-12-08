"""운영 사이클을 단계 함수로 분해 (PRD F-C3, S7).

    load_state → collect_data → build_candidates → score → plan_orders → risk_gate → submit → record

각 단계는 dataclass 를 받아 dataclass 를 돌려주며 따로 테스트할 수 있다. M0 사이클(qts/engine/auto_trade.py,
local-py 530줄 사이클 이식본)과 판단·위험관리·체결 순서를 같게 유지했고, tests/test_cycle.py 가 같은 mock 입력에서
두 사이클의 주문 목록이 같은지 대조한다.

판단 방식(signal_mode, PRD F-C1)
  spec    approved 스펙(strategies/{id}/v{n}.json)의 entry/exit 상태 신호. 백테스트 엔진과 같은 규칙:
          보유 종목은 손절 → 상태 0 이면 전량 매도, 미보유 종목은 상태 1 이면 매수 후보 → indicator 점수 순 →
          max_symbols 빈자리만큼. universe strict(기본 ON)면 universe 밖은 규칙 미적용.
          approved 스펙이 없으면 매수하지 않는다(대신 기본 규칙으로 사지 않음).
  custom  일봉 지표 점수에 사용자 임계값(QUANT_CUSTOM_BUY/SELL_SCORE) + MA20 추세 필터(매수만 보류).
  legacy  M0 동작 그대로(구 local-py 스펙 apply_to_signal). CLI 에는 없고 대조 테스트·이전 호환용.
공격 모드는 1차 제외(PRD D9) — 이 사이클은 지원하지 않으며, 설정이 켜져 있으면 M0 AutoTrader 가 처리한다.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path

from .. import strategy as legacy_strategy
from ..backtest.costs import load_costs
from ..broker import BalanceError, BrokerError, build_broker, build_market_client, tick
from ..broker import orders as O
from ..broker.base import code6
from ..broker.real_guard import LiveOrderBlocked
from ..broker.settings import OrderConfig
from ..calendar import KST, KrxCalendar, load_calendar, market_state
from ..config import Settings
from ..data.market_data import MarketData, is_krx_market_open
from ..data.panel import panel_from_candles
from ..data.universe import QUANT_STOCKS, STOCK_MAP
from ..features.formula import FormulaError, frame_from_panel
from ..features.indicators import quant_indicators, signal_basis
from ..live.guard import LiveGuard
from ..rebalance.sleeve import RebalanceConfig, build_sleeve, load_rebalance_config
from ..report.notify import build_notifier
from ..risk import risk_guard
from ..risk.sizing import atr_from_candles, size_buy
from ..store import Store
from ..strategy import signal as spec_signal
from ..strategy.spec import SpecError, StrategySpec, latest_approved
from .execution import STRATEGY, Account, OrderManager, slot_symbol

logger = logging.getLogger(__name__)

BUY_ACTIONS = ("강력 매수", "매수")
SELL_ACTIONS = ("강력 매도", "매도")
SIGNAL_MODES = ("spec", "custom", "legacy")
CYCLE_LOG_SCHEMA_VERSION = 2  # docs/schema/cycle_log.schema.json


# ── 단계 입출력 ────────────────────────────────────────────────────────────


@dataclass
class CycleContext:
    settings: Settings
    store: Store
    market: MarketData
    broker: object | None
    dry_run: bool = False
    signal_mode: str = "spec"
    models_root: Path | None = None  # ML 모델 레지스트리(기본 models/)
    orders: OrderManager | None = None  # live 모드 주문 계층(없으면 paper 가상 장부)
    calendar: KrxCalendar | None = None
    order_cfg: OrderConfig | None = None
    asof: date | None = None  # 신호 기준일(이 날 종가까지만 쓴다). None = 받은 일봉 전부
    clock: Callable[[], datetime] | None = None
    origin: str = STRATEGY  # 주문 출처. 리밸런서는 rebalance 로 risk_gate·submit 을 같이 쓴다(M7-A)
    core: RebalanceConfig | None = None  # 코어 몫 설정. 켜져 있으면 전략은 코어 현금을 쓰지 않는다

    @property
    def live(self) -> bool:
        return self.orders is not None

    def now(self) -> datetime:
        return (self.clock or (lambda: datetime.now(UTC)))()


@dataclass
class LoadedState:
    cycle_id: str
    started_at: datetime
    limits: risk_guard.RiskLimits
    halted: bool
    halt_reason: str | None
    positions: dict[str, dict]
    stop_blocked: dict[str, bool]
    account: Account | None = None  # live: 검증된 브로커 잔고(진실 원천, F-O7)
    account_error: str | None = None  # live: 잔고 검증 실패 → 이번 사이클 주문 보류
    confirm: dict | None = None  # live: 사이클 시작 체결 확인 요약
    errors: list[str] = field(default_factory=list)
    skip_reason: str | None = None  # 주문 단계까지 가지 않은 이유(balance_unavailable / data_not_ready)


@dataclass
class MarketSnapshot:
    indicators: dict[str, dict]  # 종목 → quant_indicators 결과(지표·기본 시그널·근거)
    candles: dict[str, list[dict]]  # 종목 → 일봉(spec 모드 DSL 계산용)
    prices: dict[str, float]
    errors: list[dict]  # 데이터를 못 받은 종목(사이클 로그 signals 에 '판단 불가'로 남김)


@dataclass
class Candidates:
    symbols: list[str]  # 이번 사이클에 판단할 종목(순서 = 처리 순서)
    spec: StrategySpec | None = None
    legacy_spec: dict | None = None
    strategy_log: dict = field(default_factory=dict)
    note: str | None = None


@dataclass
class ScoredSymbol:
    symbol: str
    name: str
    price: float
    action: str  # 화면·로그용 문구(매수/매도/관망/보유 …)
    side: str | None  # buy | sell | None
    score: float | None
    reasons: list[str]
    error: str | None = None
    basis: dict = field(default_factory=dict)
    state: int | None = None  # spec 모드 상태 신호
    sell_ratio: float | None = None  # None = 설정 sell_ratio
    ml: dict | None = None  # {score, rank, model_id, trained_until} (PRD §4.9)
    entry: bool | None = None  # spec 모드 entry/exit 산식 값(마지막 봉)
    exit: bool | None = None


@dataclass
class Scores:
    items: list[ScoredSymbol]
    ml: dict = field(default_factory=dict)  # 모델 정보·경고(사이클 로그 settings.strategy.ml)


@dataclass
class SizingRule:
    """매수 수량 F-R1 입력. risk_gate 가 그 시점의 자산·현금·비중과 함께 size_buy 로 수량을 정한다."""

    budget: float
    atr: float | None
    risk_pct: float | None  # None = ATR 룰 끔
    atr_mult: float
    scale: float | None = None  # ML weight 계수


@dataclass
class PlannedOrder:
    symbol: str
    name: str
    side: str
    qty: int
    price: float  # 신호 가격(기준일 종가)
    reasons: list[str]
    sizing: dict = field(default_factory=dict)  # 수량을 정한 한도별 수량(사이클 로그 candidates[].sizing)
    rule: SizingRule | None = None  # 매수만. legacy 모드는 None(M0 수량 그대로)


@dataclass
class OrderPlan:
    orders: list[PlannedOrder]
    notes: list[str] = field(default_factory=list)


@dataclass
class GateResult:
    approved: list[PlannedOrder]
    skipped: list[dict]
    risk: dict
    halted: bool = False
    halt_reason: str | None = None
    position_values: dict[str, float] = field(default_factory=dict)
    start_equity: float = 0.0
    cash_available: float | None = None  # live: 주문가능 현금(미체결 매수 대금 차감)


@dataclass
class Submission:
    trades: list[dict]
    orders: list[str] = field(default_factory=list)  # 이번 사이클에 만든 client_order_id
    session: str | None = None  # live: 제출 시점 장 상태


# ── 1. load_state ─────────────────────────────────────────────────────────


def load_state(ctx: CycleContext) -> LoadedState:
    """paper: 가상 장부 보유. live: 열린 주문 체결 확인 → 브로커 잔고 검증 → 봇 소유 범위 보유(F-O5·F-O7·F-O8)."""
    store = ctx.store
    store.refresh_risk()  # 다른 프로세스의 kill·resume 반영
    started_at = ctx.now().astimezone(UTC)
    limits = risk_guard.RiskLimits.from_settings(ctx.settings, store)
    halted = limits.kill_switch or store.risk.get("auto_enabled") is False
    st = LoadedState(
        cycle_id=store.new_cycle_id(started_at),
        started_at=started_at,
        limits=limits,
        halted=halted,
        halt_reason=(store.risk.get("halt_reason") or "비상 정지 스위치 ON") if halted else None,
        positions=store.positions(),
        stop_blocked=dict(store.risk.get("stop_blocked") or {}),
    )
    if not ctx.live or halted:
        if ctx.live:
            st.positions = {}
        return st
    assert ctx.orders is not None
    if not ctx.dry_run:
        st.confirm = ctx.orders.confirm()
        st.errors.extend(st.confirm.get("errors") or [])
    try:
        st.account = ctx.orders.account()
    except (BalanceError, BrokerError) as exc:
        st.account_error = f"잔고 확인 실패 — 이번 사이클 주문 보류: {exc}"
        st.errors.append(st.account_error)
        st.positions = {}
        return st
    st.positions = ctx.orders.bot_positions(st.account)
    return st


# ── 2. collect_data ───────────────────────────────────────────────────────


def candle_date(row: dict) -> date:
    return datetime.fromtimestamp(int(row["time"]), KST).date()


def collect_data(ctx: CycleContext) -> MarketSnapshot:
    """유니버스 전체의 일봉·지표·현재가. 데이터를 못 받은 종목은 '판단 불가'.

    ctx.asof 가 있으면(live) 그날 종가까지만 쓴다 — 장중 미완성 봉으로 신호를 내지 않는다(백테스트 = 종가 신호 →
    다음 거래일 시가 주문과 같게). 마지막 봉이 asof 보다 이르면 '전일 종가 미확정'으로 판단하지 않는다.
    """
    indicators: dict[str, dict] = {}
    candles: dict[str, list[dict]] = {}
    prices: dict[str, float] = {}
    errors: list[dict] = []
    for stock in QUANT_STOCKS:
        symbol = stock["symbol"]
        try:
            data = ctx.market.daily_candles(symbol)
            rows = data.get("candles") or []
            if ctx.asof is not None:
                rows = [r for r in rows if candle_date(r) <= ctx.asof]
                last = candle_date(rows[-1]) if rows else None
                if last != ctx.asof:
                    raise ValueError(f"기준일 {ctx.asof} 종가 미확정(마지막 봉 {last})")
            ind = quant_indicators(symbol, rows, data.get("source") or "")
            indicators[symbol] = ind
            candles[symbol] = rows
            if ind.get("current_price"):
                prices[symbol] = float(ind["current_price"])
        except Exception as exc:  # 한 종목 실패로 사이클 전체를 멈추지 않는다(M0 와 같음)
            logger.warning("지표 계산 실패 %s: %s", symbol, exc)
            errors.append(
                {
                    "symbol": symbol,
                    "name": stock["name"],
                    "error": f"지표 계산 실패: {exc}",
                    "action": "판단 불가",
                    "score": 0,
                    "reasons": ["시장 데이터를 받지 못해 판단하지 않았습니다"],
                    "basis": {},
                }
            )
    return MarketSnapshot(indicators, candles, prices, errors)


# ── 3. build_candidates ───────────────────────────────────────────────────


def pick_symbols(settings: Settings, indicators: dict[str, dict]) -> list[str]:
    """M0 pick_symbols 와 같다: manual 목록 또는 지표 점수 상위 N."""
    if settings.symbol_source == "manual":
        picked = [sym for sym in settings.selected_symbols if sym in STOCK_MAP]
        if picked:
            return picked
        logger.warning("manual 종목이 유니버스에 없어 상위 %d개로 대체합니다", settings.ai_top_n)
        return [x["symbol"] for x in QUANT_STOCKS[: settings.ai_top_n]]
    ranked = sorted(
        (
            (stock["symbol"], int(((indicators.get(stock["symbol"]) or {}).get("signal") or {}).get("score", 0)))
            for stock in QUANT_STOCKS
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    return [sym for sym, _ in ranked[: min(settings.ai_top_n, len(QUANT_STOCKS))]]


def build_candidates(ctx: CycleContext, state: LoadedState, snap: MarketSnapshot) -> Candidates:
    s = ctx.settings
    mode = ctx.signal_mode
    log = {"id": s.strategy_id, "version": 0, "applied": False, "mode": mode}

    if mode == "custom":
        if s.strategy_id:
            log["ignored"] = "사용자 설정 모드 — 전략 스펙 미적용"
        return Candidates(pick_symbols(s, snap.indicators), strategy_log=log)

    if mode == "legacy":
        targets = pick_symbols(s, snap.indicators)
        spec = legacy_strategy.load(s.strategy_id) if s.strategy_id else None
        if s.strategy_id:
            if spec:
                targets = legacy_strategy.apply_to_symbols(targets, spec)
                log.update(version=int(spec.get("version") or 0), applied=True)
            else:
                log["error"] = f"strategies/legacy/{s.strategy_id}.json 을 읽지 못해 기본 규칙 사용"
        return Candidates(targets, legacy_spec=spec, strategy_log=log)

    # spec 모드: approved 스펙만 사용(F-S3)
    spec = None
    if s.strategy_id:
        try:
            spec = latest_approved(s.strategy_id)
        except SpecError as exc:
            log["error"] = str(exc)
    if spec is None:
        log["error"] = log.get("error") or (
            f"approved 스펙 없음: {s.strategy_id}" if s.strategy_id else "spec 모드인데 전략(--strategy)이 없음"
        )
        held = [sym for sym in state.positions if sym in STOCK_MAP]
        return Candidates(
            held,
            strategy_log=log,
            note="spec 모드 — approved 전략 스펙이 없어 이번 사이클 매수를 보류합니다(보유 종목은 판단하지 않음).",
        )
    log.update(version=spec.version, applied=True, checksum=spec.checksum, universe_strict=s.spec_universe_strict)
    universe = spec_signal.in_universe(spec, [x["symbol"] for x in QUANT_STOCKS], strict=s.spec_universe_strict)
    held_outside = [sym for sym in state.positions if sym not in universe]
    if held_outside:
        log["held_outside_universe"] = held_outside  # 규칙 미적용(봇 소유 범위 판단은 M4)
    note = None
    if not universe:
        log["universe_empty"] = True
        note = "스펙 universe 와 거래 대상의 교집합이 없어 매수를 보류합니다(유니버스 엄격 적용 ON)."
    return Candidates(universe, spec=spec, strategy_log=log, note=note)


# ── 4. score ──────────────────────────────────────────────────────────────


def apply_custom_rules(signal: dict, indicators: dict | None, buy_th: int, sell_th: int, trend: bool) -> dict:
    """lumina app/services/signal_mode.py @ 3459717 apply_custom_rules 이식(설정값을 인자로 받도록 변경)."""
    score = float(signal.get("score", 0) or 0)
    if score >= buy_th:
        action = "강력 매수" if score >= buy_th + 2 else "매수"
    elif score <= sell_th:
        action = "강력 매도" if score <= sell_th - 2 else "매도"
    else:
        action = "관망"
    reasons = [
        *(signal.get("reasons") or []),
        f"사용자 설정: 점수 {score:+.0f} (매수≥{buy_th:+d} / 매도≤{sell_th:+d}) → {action}",
    ]
    if trend and action in BUY_ACTIONS:
        ind = indicators or {}
        ma20 = (ind.get("ma20") or [None])[-1] if isinstance(ind.get("ma20"), list) else ind.get("ma20")
        price = ind.get("current_price")
        if ma20 is None or price is None:
            action = "관망"
            reasons.append("추세 필터: MA20 을 계산할 데이터가 없어 매수 보류")
        elif float(price) <= float(ma20):
            action = "관망"
            reasons.append(f"추세 필터: 현재가 {float(price):,.0f} ≤ MA20 {float(ma20):,.0f} → 매수 보류")
        else:
            reasons.append(f"추세 필터 통과: 현재가 > MA20 {float(ma20):,.0f}")
    return {**signal, "action": action, "reasons": reasons, "custom_rules": True}


def _side_of(action: str) -> str | None:
    return "buy" if action in BUY_ACTIONS else "sell" if action in SELL_ACTIONS else None


def score(ctx: CycleContext, state: LoadedState, snap: MarketSnapshot, cand: Candidates) -> Scores:
    s = ctx.settings
    items: list[ScoredSymbol] = []
    if cand.spec is not None:
        scored = _score_spec(ctx, state, snap, cand)
        _attach_ml(ctx, snap, cand, scored)
        return scored
    for symbol in cand.symbols:
        stock = STOCK_MAP.get(symbol)
        if not stock:
            continue
        ind = snap.indicators.get(symbol) or {}
        signal = dict(ind.get("signal") or {})
        if ctx.signal_mode == "custom":
            signal = apply_custom_rules(signal, ind, s.custom_buy_score, s.custom_sell_score, s.custom_trend_filter)
        elif cand.legacy_spec:
            signal = legacy_strategy.apply_to_signal(signal, cand.legacy_spec, None, ind)
        elif ctx.signal_mode == "spec":
            continue  # approved 스펙이 없으면 판단하지 않는다
        price = ind.get("current_price")
        if not price:
            continue
        action = signal.get("action", "관망")
        items.append(
            ScoredSymbol(
                symbol=symbol,
                name=stock["name"],
                price=float(price),
                action=action,
                side=_side_of(action),
                score=signal.get("score", 0),
                reasons=[str(r) for r in (signal.get("reasons") or [])],
                error=signal.get("error"),
                basis=signal_basis(ind),
            )
        )
    return Scores(items)


def _score_spec(ctx: CycleContext, state: LoadedState, snap: MarketSnapshot, cand: Candidates) -> Scores:
    spec = cand.spec
    assert spec is not None
    items: list[ScoredSymbol] = []
    stop = spec.stops.stop_loss_pct
    for symbol in cand.symbols:
        stock = STOCK_MAP[symbol]
        ind = snap.indicators.get(symbol) or {}
        price = snap.prices.get(symbol)
        rows = snap.candles.get(symbol) or []
        if not price or not rows:
            continue
        try:
            df = frame_from_panel(panel_from_candles({symbol: rows}), symbol)
            sig = spec_signal.symbol_signals(df, spec)
        except (FormulaError, ValueError) as exc:
            items.append(
                ScoredSymbol(symbol, stock["name"], float(price), "판단 불가", None, None, [str(exc)], error=str(exc))
            )
            continue
        st = int(sig.state.iloc[-1])
        sc = sig.score.iloc[-1]
        pos = state.positions.get(symbol)
        decision = spec_signal.decide(
            held=bool(pos and int(pos.get("quantity") or 0) > 0),
            state=st,
            close=float(df["close"].iloc[-1]),
            entry_price=float(pos.get("avg_price") or 0) if pos else None,
            stop_loss_pct=stop,
            stop_blocked=bool(state.stop_blocked.get(symbol)),
        )
        action = {"buy": "매수", "sell": "매도", "hold": "보유", "none": "관망"}[decision.action]
        items.append(
            ScoredSymbol(
                symbol=symbol,
                name=stock["name"],
                price=float(price),
                action=action,
                side=decision.action if decision.action in ("buy", "sell") else None,
                score=None if sc != sc else round(float(sc), 6),  # NaN → None
                reasons=[
                    f"전략 {spec.id} v{spec.version}: entry={bool(sig.entry.iloc[-1])} exit={bool(sig.exit.iloc[-1])}",
                    decision.reason,
                ],
                # 산식 원문과 값도 남긴다: 나중에 스펙이 바뀌어도 그때의 판단을 설명할 수 있다(챗봇 explain_signal)
                basis={
                    **signal_basis(ind),
                    "entry_expr": spec.entry,
                    "exit_expr": spec.exit,
                    "params": dict(spec.params),
                    "variables": spec_signal.expr_variables(df, spec),
                },
                state=st,
                sell_ratio=1.0,  # 상태 신호 청산은 전량(백테스트 엔진과 같음)
                entry=bool(sig.entry.iloc[-1]),
                exit=bool(sig.exit.iloc[-1]),
            )
        )
    return Scores(items)


def _attach_ml(ctx: CycleContext, snap: MarketSnapshot, cand: Candidates, scored: Scores) -> None:
    """스펙 ml.enabled 이면 모델(스펙 model_id, 없으면 최신 adopted)로 universe 단면 점수를 붙인다(PRD §4.3·§4.9).

    채택되지 않았거나 모델이 없으면 점수는 기록하되(있으면) combine 에서 off 로 떨어진다. ML 은 청산을 막지 못한다.
    """
    spec = cand.spec
    assert spec is not None
    if not spec.ml.enabled:
        scored.ml = {"use": "off"}
        return
    from ..ml import registry
    from ..ml.pipeline import MlConfig, latest_scores

    info: dict = {"use": spec.ml.use, "model_id": spec.ml.model_id, "adopted": False, "warnings": []}
    scored.ml = info
    try:
        if spec.ml.model_id:
            model, meta = registry.load_model(spec.ml.model_id, ctx.models_root)
        else:
            meta = registry.latest_adopted(ctx.models_root)
            if meta is None:
                info["warnings"].append("채택(adopted)된 ML 모델이 없어 규칙만(off)으로 판단합니다.")
                return
            model, meta = registry.load_model(meta["model_id"], ctx.models_root)
    except (registry.ModelError, ValueError, OSError) as exc:
        info["warnings"].append(f"ML 모델을 읽지 못해 규칙만(off)으로 판단합니다: {exc}")
        return
    info.update(model_id=meta["model_id"], adopted=bool(meta.get("adopted")), trained_until=meta.get("trained_until"))
    judged = ((meta.get("validation") or {}).get("spec") or "").split("@")[0]
    if judged and judged != spec.id:  # 채택은 판정 스펙의 샤프 개선을 본 것이라 다른 스펙에는 보장되지 않는다(M3 위험)
        info["warnings"].append(f"모델 채택 판정은 스펙 {judged} 로 했습니다 — {spec.id} 에서는 검증되지 않았습니다.")
    # 단면 표준화는 학습 때와 같은 종목 집합(모델 universe ∩ 받은 일봉)으로 한다. 점수는 스펙 후보에만 붙인다.
    pool = meta.get("universe") or list(snap.candles)
    candles = {sym: snap.candles[sym] for sym in pool if snap.candles.get(sym)}
    if not candles:
        info["warnings"].append("ML 점수를 낼 일봉이 없습니다.")
        return
    try:
        result, asof = latest_scores(model, panel_from_candles(candles), MlConfig.load())
    except (ValueError, KeyError) as exc:
        info["warnings"].append(f"ML 점수 계산 실패 — 규칙만(off)으로 판단합니다: {exc}")
        return
    info["asof"] = asof
    info["scores"] = True
    for item in scored.items:
        r = result.get(item.symbol)
        item.ml = {
            "score": None if r is None else r["score"],
            "rank": None if r is None else r["rank"],
            "of": None if r is None else r["of"],
            "pred": None if r is None else r["pred"],
            "model_id": meta["model_id"],
            "trained_until": meta.get("trained_until"),
            "shap_top": (r or {}).get("shap_top", []),
            "shap_base": (r or {}).get("shap_base"),
            "shap_method": (r or {}).get("shap_method"),
        }


# ── 5. plan_orders ────────────────────────────────────────────────────────


def _sizing_rule(
    ctx: CycleContext, snap: MarketSnapshot | None, symbol: str, spec: StrategySpec | None, scale: float | None = None
) -> SizingRule:
    s = ctx.settings
    ps = spec.position_sizing if spec is not None else None
    risk = ps.risk_per_trade_pct if ps else s.risk_per_trade_pct
    return SizingRule(
        budget=s.per_trade_budget * s.buy_ratio,
        atr=atr_from_candles(snap.candles.get(symbol) or []) if snap is not None else None,
        risk_pct=risk if risk and snap is not None else None,
        atr_mult=ps.atr_mult if ps else s.risk_atr_mult,
        scale=scale,
    )


def plan_orders(
    ctx: CycleContext, state: LoadedState, scores: Scores, cand: Candidates, snap: MarketSnapshot | None = None
) -> OrderPlan:
    """주문 계획. 수량은 1회 예산 기준 잠정치이고 risk_gate 가 F-R1(ATR·비중·예산·현금 최소값)로 확정한다.

    spec 모드는 매도 먼저, 매수는 점수 순·빈자리만큼. snap 이 없으면 ATR 룰 없이 계획한다(단계 단위 테스트용).
    """
    s = ctx.settings
    if cand.spec is None:  # M0 와 같은 순서: 종목 순서대로 매수/매도
        orders = []
        for item in scores.items:
            if item.side == "buy":
                qty = int(s.per_trade_budget * s.buy_ratio / item.price)
                rule = None
                if ctx.signal_mode == "legacy":
                    qty = max(1, qty)  # M0: 예산보다 비싼 종목도 1주
                else:
                    rule = _sizing_rule(ctx, snap, item.symbol, None)
                orders.append(
                    PlannedOrder(
                        item.symbol, item.name, "buy", qty, item.price, item.reasons, {"budget_qty": qty}, rule
                    )
                )
            elif item.side == "sell":
                held = state.positions.get(item.symbol)
                if not held:
                    continue
                ratio = s.sell_ratio if item.sell_ratio is None else item.sell_ratio
                q = int(held["quantity"])
                qty = q if ratio >= 1.0 else max(1, int(q * ratio))
                orders.append(
                    PlannedOrder(item.symbol, item.name, "sell", qty, item.price, item.reasons, {"requested": qty})
                )
        return OrderPlan(orders)

    spec = cand.spec
    sells = [i for i in scores.items if i.side == "sell" and state.positions.get(i.symbol)]
    buys = [i for i in scores.items if i.side == "buy"]
    buys.sort(key=lambda i: (i.score is None, -(i.score or 0.0), cand.symbols.index(i.symbol)))  # 규칙 점수 순
    ml_scores = None
    if scores.ml.get("scores"):
        ml_scores = {i.symbol: (i.ml or {}).get("score") for i in buys}
    combined = spec_signal.combine(
        [i.symbol for i in buys],
        ml_scores,
        spec.ml.effective_use,
        max_symbols=spec.position_sizing.max_symbols,
        adopted=bool(scores.ml.get("adopted")),
    )
    if spec.ml.enabled:
        scores.ml["applied_use"] = combined.use
        scores.ml["warnings"] = [*scores.ml.get("warnings", []), *combined.warnings]
    by_symbol = {i.symbol: i for i in buys}
    ordered = [by_symbol[sym] for sym in combined.symbols]
    held_count = sum(1 for p in state.positions.values() if int(p.get("quantity") or 0) > 0)
    slots = max(0, spec.position_sizing.max_symbols - (held_count - len(sells)))
    orders = []
    for i in sells:
        q = int(state.positions[i.symbol]["quantity"])
        orders.append(PlannedOrder(i.symbol, i.name, "sell", q, i.price, i.reasons, {"requested": q}))
    notes = []
    for i in ordered[:slots]:
        qty = int(s.per_trade_budget * s.buy_ratio / i.price)
        reasons = list(i.reasons)
        if combined.use != "off":
            rank = combined.ranks.get(i.symbol)
            reasons.append(f"ML 순위 {rank}/{len(combined.ranks)}" if rank else "ML 점수 없음")
        sizing = {"budget_qty": qty}
        w = combined.weights.get(i.symbol, 1.0)
        if combined.use == "weight":
            qty = int(qty * w)
            sizing["ml_weight_qty"] = qty
            reasons.append(f"ML 수량 계수 {w:.2f}")
        rule = _sizing_rule(ctx, snap, i.symbol, spec, w if combined.use == "weight" else None)
        orders.append(PlannedOrder(i.symbol, i.name, "buy", qty, i.price, reasons, sizing, rule))
    buys = ordered
    if len(buys) > slots:
        notes.append(
            f"매수 후보 {len(buys)}개 중 빈자리 {slots}개만 주문(max_symbols={spec.position_sizing.max_symbols})"
        )
    return OrderPlan(orders, notes)


# ── 6. risk_gate ──────────────────────────────────────────────────────────


def risk_gate(ctx: CycleContext, state: LoadedState, snap: MarketSnapshot, plan: OrderPlan) -> GateResult:
    """일손실 한도(사전) → 주문별 일 주문 수·종목 비중·섹터 비중·(live) 매도가능·현금·쿨다운.

    주문 순서대로 앞 주문이 체결된다고 보고 누적한다. live 는 브로커 잔고 기준이고, 미체결 매수 금액을 비중·현금에
    미리 넣는다(F-R3). 위험 상태 저장소를 쓸 수 없으면 주문하지 않는다(F-R5).
    """
    store, limits = ctx.store, state.limits
    core_sleeve, core_error = None, None
    if ctx.live and state.account is not None:
        acct = state.account
        equity_now = acct.total_eval
        position_values = {sym: acct.value_of(sym) for sym in _held_symbols(acct)}
        exposure = ctx.orders.open_buy_exposure()
        for sym, v in exposure.items():
            position_values[sym] = position_values.get(sym, 0.0) + v
        cash_available = max(0.0, acct.cash - sum(exposure.values()))
        if ctx.core is not None and ctx.core.active(ctx.orders.env):
            try:
                core_sleeve = build_sleeve(ctx.orders, ctx.core, acct, load_costs(ctx.settings.costs_path))
                cash_available = core_sleeve.cash_for(ctx.origin, acct.cash, sum(exposure.values()))
            except Exception as exc:  # noqa: BLE001 - 칸막이를 계산할 수 없으면 매수하지 않는다(매도는 계속)
                core_error = f"코어 몫 계산 실패 — 매수 보류: {exc}"
                cash_available = 0.0
    else:
        _cash, equity_now, position_values = store.equity(snap.prices)
        exposure, cash_available = {}, None
    store_error = None
    if ctx.live and not ctx.dry_run:
        try:  # F-R5: 위험 상태(일 시작 자산·쿨다운·일 주문 수)를 기록할 수 없으면 주문 금지
            store.save()
            store.conn.execute("SELECT COUNT(*) FROM risk_state").fetchone()
            start_equity = risk_guard.day_start_equity(store, equity_now)
        except Exception as exc:  # noqa: BLE001
            store_error = f"위험 상태 저장소 사용 불가 — 주문 금지: {exc}"
            start_equity = float((store.risk.get("day_start_equity") or {}).get(risk_guard.today_key()) or equity_now)
    else:
        start_equity = risk_guard.day_start_equity(store, equity_now)
    day_pnl = risk_guard.daily_pnl_pct(start_equity, equity_now)
    orders_today = risk_guard.orders_today(store)
    risk = {
        "day_start_equity": round(start_equity, 2),
        "equity": round(equity_now, 2),
        "day_pnl_pct": day_pnl,
        "orders_today": orders_today,
        "limits": limits.to_dict(),
        "skipped": [],
    }
    if core_error:
        risk["core_error"] = core_error
        state.errors.append(core_error)
    if core_sleeve is not None:
        risk["core"] = core_sleeve.to_dict()
    if exposure:
        risk["open_buy_exposure"] = {k: round(v, 2) for k, v in exposure.items()}
    if cash_available is not None:
        risk["cash_available"] = round(cash_available, 2)
    if risk_guard.daily_loss_breached(start_equity, equity_now, limits.daily_loss_limit_pct):
        reason = f"일손실 한도 초과: 당일 {day_pnl:+.2f}% ≤ -{limits.daily_loss_limit_pct}%"
        risk.update(halted=True, reason=reason)
        return GateResult(
            [], [], risk, halted=True, halt_reason=reason, position_values=position_values, start_equity=start_equity
        )
    if store_error:
        risk["store_error"] = store_error
        skipped = [_skip(o, "risk_store_unavailable", store_error) for o in plan.orders]
        risk["skipped"] = [_public_skip(x) for x in skipped]
        return GateResult([], skipped, risk, position_values=position_values, start_equity=start_equity)

    sector_of = {x["symbol"]: x.get("sector") for x in QUANT_STOCKS}
    approved: list[PlannedOrder] = []
    skipped: list[dict] = []
    projected = orders_today
    cash_left = cash_available
    sizing_equity, core_values = equity_now, {}
    if (
        core_sleeve is not None and ctx.origin == STRATEGY
    ):  # 전략 수량은 전략 몫 자산으로, 비중 상한은 계좌 전체로도 본다
        sizing_equity = max(0.0, equity_now - core_sleeve.nav)
        core_values = core_sleeve.values
    commission = load_costs(ctx.settings.costs_path).commission_rate if ctx.live else 0  # paper 장부는 수수료가 없다
    paper_cash = None if ctx.live else store.cash
    for order in plan.orders:
        sizing = dict(order.sizing)
        if limits.max_orders_per_day > 0 and projected >= limits.max_orders_per_day:
            skipped.append(_skip(order, "daily_order_limit", f"일 주문 수 한도 {limits.max_orders_per_day}건 도달"))
            continue
        qty, note = order.qty, None
        if ctx.live:
            dup = ctx.orders.ordered_today(order.symbol, order.side, ctx.origin)
            if dup is not None:
                skipped.append(
                    _skip(
                        order,
                        "already_ordered_today",
                        f"오늘 같은 종목·방향 주문 있음({dup.status}, {dup.client_order_id})",
                    )
                )
                continue
        if order.side == "buy":
            f_r1 = None
            if order.rule is not None:
                code, detail, f_r1 = _size_order(
                    order,
                    sizing,
                    sizing_equity,
                    cash_left if ctx.live else paper_cash,
                    max(0.0, position_values.get(order.symbol, 0.0) - core_values.get(order.symbol, 0.0)),
                    limits.max_position_pct,
                    commission,
                    live=ctx.live,
                )
                if code and code != "position_cap":
                    skipped.append(_skip(replace(order, sizing=sizing), code, detail))
                    continue
            qty, note = risk_guard.cap_buy_quantity(
                qty, order.price, position_values.get(order.symbol, 0.0), equity_now, limits.max_position_pct
            )
            if f_r1 is None:
                sizing["weight_cap"] = qty
            else:
                if 0 < f_r1 < qty and sizing["binding"] == "atr_rule":
                    note = f"ATR 룰(1회 위험 {order.rule.risk_pct:g}%)로 수량 {qty}→{f_r1}주 축소"
                qty = min(qty, f_r1)
            if qty <= 0:
                skipped.append(_skip(order, "position_cap", note or "위험관리 규칙"))
                continue
            sector = sector_of.get(order.symbol)
            if sector and limits.sector_cap_pct > 0:
                used = sum(v for sym, v in position_values.items() if sector_of.get(sym) == sector)
                qty2, snote = risk_guard.cap_sector_quantity(qty, order.price, used, equity_now, limits.sector_cap_pct)
                sizing["sector_cap"] = qty2
                if qty2 <= 0:
                    skipped.append(_skip(order, "sector_cap", f"{sector} {snote}"))
                    continue
                if qty2 < qty:
                    note = f"{sector} {snote}"
                qty = qty2
            if cash_left is not None and order.rule is None:
                cash_qty = int(cash_left // order.price) if order.price > 0 else 0
                sizing["cash_cap"] = cash_qty
                if cash_qty <= 0:
                    skipped.append(_skip(order, "cash", f"주문가능 현금 부족({cash_left:,.0f}원)"))
                    continue
                if cash_qty < qty:
                    note = f"주문가능 현금으로 수량 {qty}→{cash_qty}주 축소"
                    qty = cash_qty
        elif ctx.live and state.account is not None:
            qty, snote = ctx.orders.sellable(order.symbol, qty, state.account, ctx.origin)
            sizing["sell_available"] = qty
            if qty <= 0:
                skipped.append(_skip(order, "sell_unavailable", snote or "매도 가능 수량 없음"))
                continue
            note = snote
        if not ctx.dry_run and not risk_guard.acquire_order_slot(
            store, slot_symbol(order.symbol, ctx.origin), order.side, limits.cooldown_min
        ):
            skipped.append(
                _skip(order, "cooldown", f"중복 주문 방지: {limits.cooldown_min}분 내 동일 종목·방향 주문 존재")
            )
            continue
        reasons = [*order.reasons, f"위험관리: {note}"] if note else order.reasons
        sizing["final"] = qty
        approved.append(PlannedOrder(order.symbol, order.name, order.side, qty, order.price, reasons, sizing))
        projected += 1
        if order.side == "buy":
            position_values[order.symbol] = position_values.get(order.symbol, 0.0) + qty * order.price
            if cash_left is not None:
                cash_left -= qty * order.price
            if paper_cash is not None:
                paper_cash -= qty * order.price
        elif paper_cash is not None:
            paper_cash += qty * order.price
    risk["skipped"] = [_public_skip(x) for x in skipped]
    return GateResult(
        approved,
        skipped,
        risk,
        position_values=position_values,
        start_equity=start_equity,
        cash_available=cash_available,
    )


_SIZE_SKIP = {
    "atr_rule": ("atr_rule", "ATR 룰로 1주도 살 수 없음(변동성이 큼)"),
    "weight_cap": ("position_cap", "종목 비중 한도로 1주도 살 수 없음"),
    "budget_qty": ("budget", "1회 예산으로 1주도 살 수 없음"),
    "cash_cap": ("cash", "주문가능 현금 부족"),
}


def _size_order(
    order: PlannedOrder, sizing: dict, equity: float, cash: float | None, held_value: float, max_pct: float, commission,
    *, live: bool,
) -> tuple[str | None, str, int]:  # fmt: skip
    """F-R1 수량. (생략 코드 또는 None, 사유, 수량). sizing 에 상한별 수량을 적는다.

    paper 는 현금이 1주 값도 안 되면 생략하지 않고 넘긴다 — 가상 장부가 '잔고 부족'으로 기록한다(M0 와 같음).
    """
    rule = order.rule
    assert rule is not None
    if rule.risk_pct and rule.atr is None:
        return "atr_unavailable", "일봉이 부족해 ATR 을 계산할 수 없음 — 매수하지 않음", 0
    if not live and cash is not None and cash < order.price:
        cash = None
    sized = size_buy(
        price=order.price,
        equity=equity,
        budget=rule.budget,
        cash=cash,
        max_position_pct=max_pct,
        held_value=held_value,
        risk_pct=rule.risk_pct,
        atr=rule.atr,
        atr_mult=rule.atr_mult,
        commission_rate=commission,
        scale=rule.scale,
    )
    sizing.update(sized.to_dict())
    if sized.final > 0:
        return None, "", sized.final
    if getattr(sized, sized.binding) > 0:
        return "ml_weight", f"ML 수량 계수 {rule.scale:.2f} 를 곱하니 0주", 0
    code, detail = _SIZE_SKIP[sized.binding]
    return code, f"{detail} (가격 {order.price:,.0f}원)", 0


def _held_symbols(acct: Account) -> list[str]:
    from .execution import symbol_of

    return [symbol_of(code) for code in acct.holdings]


def _skip(order: PlannedOrder, code: str, detail: str) -> dict:
    return {
        "symbol": order.symbol,
        "name": order.name,
        "side": order.side,
        "reason": code,
        "detail": detail,
        "price": order.price,
        "sizing": order.sizing,
    }


def _public_skip(sk: dict) -> dict:
    return {k: sk[k] for k in ("symbol", "name", "side", "reason", "detail")}


# ── 7. submit ─────────────────────────────────────────────────────────────


def submit(ctx: CycleContext, state: LoadedState, gate: GateResult) -> Submission:
    """paper: 가상 장부 체결. live: 주문 계층(PENDING → 전송 → ACCEPTED/UNKNOWN/REJECTED), 장부는 체결 확인 뒤(F-O7).

    미체결·생략이면 쿨다운 슬롯 반환(F-R3).
    """
    if ctx.live:
        return _submit_live(ctx, state, gate)
    s, store = ctx.settings, ctx.store
    trades: list[dict] = []
    for order in gate.approved:
        reason_text = f"[{s.mode}] " + " | ".join(str(r) for r in order.reasons)
        if ctx.dry_run:
            trades.append(_dry_trade(order, reason_text))
            continue
        trade = store.execute_trade(
            order.symbol, order.name, order.side, order.price, order.qty, reason_text, cycle_id=state.cycle_id
        )
        trades.append({**trade, "type": "auto"})
        if trade.get("status") != "filled":
            risk_guard.release_order_slot(store, order.symbol, order.side)
            continue
        gate.risk["orders_today"] = risk_guard.increment_orders_today(store)
    return Submission(trades)


def _dry_trade(order: PlannedOrder, reason_text: str) -> dict:
    return {
        "time": datetime.now(UTC).isoformat(),
        "symbol": order.symbol,
        "name": order.name,
        "action": order.side,
        "quantity": order.qty,
        "price": order.price,
        "reason": reason_text,
        "status": "dry_run",
        "type": "auto",
    }


def _skip_trade(order: PlannedOrder, code: str, detail: str) -> dict:
    return {
        "time": datetime.now(UTC).isoformat(),
        "symbol": order.symbol,
        "name": order.name,
        "action": order.side,
        "quantity": 0,
        "price": order.price,
        "reason": f"[주문 생략] {detail}",
        "status": "skipped",
        "skip_code": code,
        "type": "auto",
    }


def _submit_live(ctx: CycleContext, state: LoadedState, gate: GateResult) -> Submission:
    s, store, mgr = ctx.settings, ctx.store, ctx.orders
    assert mgr is not None and state.account is not None
    cfg = ctx.order_cfg or mgr.cfg
    trades: list[dict] = []
    coids: list[str] = []
    if ctx.dry_run:
        return Submission([_dry_trade(o, f"[{s.run_mode}] " + " | ".join(o.reasons)) for o in gate.approved])
    cal = ctx.calendar or load_calendar()
    session, why = market_state(ctx.now(), cal)
    if session != "open" and (s.kis_enforce_market_hours or mgr.env != "mock"):  # 장 시간 무시는 mock 리허설만
        for order in gate.approved:  # 휴장일·장외: submit 단계를 건너뛰고 사유 기록(PRD 작업 9)
            risk_guard.release_order_slot(store, slot_symbol(order.symbol, ctx.origin), order.side)
            trades.append(_skip_trade(order, f"market_{session}", why))
            gate.skipped.append(_skip(order, f"market_{session}", why))
        gate.risk["skipped"] = [_public_skip(x) for x in gate.skipped]
        return Submission(trades, [], session)
    cash_left = gate.cash_available if gate.cash_available is not None else state.account.cash
    for order in gate.approved:
        reason_text = f"[{s.run_mode}] " + " | ".join(str(r) for r in order.reasons)

        def give_up(code: str, detail: str, order=order) -> None:
            risk_guard.release_order_slot(store, slot_symbol(order.symbol, ctx.origin), order.side)
            trades.append(_skip_trade(order, code, detail))
            gate.skipped.append(_skip(order, code, detail))

        try:  # F-D4: 주문 직전 현재가 재조회
            quote = ctx.market.quote(order.symbol)
            ref = float(quote.get("price") or 0)
        except Exception as exc:  # noqa: BLE001
            give_up("requote_failed", f"주문 직전 현재가 조회 실패: {exc}")
            continue
        if ref <= 0:
            give_up("requote_failed", "주문 직전 현재가 0")
            continue
        move = abs(ref / order.price - 1) * 100 if order.price else 0.0
        if move > cfg.max_requote_move_pct:
            give_up("price_moved", f"현재가 {ref:,.0f} 가 신호 가격 {order.price:,.0f} 대비 {move:.1f}% 움직임")
            continue
        offset = cfg.buy_offset_ticks if order.side == "buy" else cfg.sell_offset_ticks
        limit = tick.limit_price(ref, order.side, offset)
        upper, lower = quote.get("upper_limit"), quote.get("lower_limit")
        if order.side == "buy" and upper:
            limit = min(limit, tick.round_down(float(upper)))
        if order.side == "sell" and lower:
            limit = max(limit, tick.round_up(float(lower)))
        qty = order.qty
        if order.side == "buy":
            cash_qty = int(cash_left // limit) if limit > 0 else 0
            if cash_qty <= 0:
                give_up("cash", f"주문가능 현금 부족({cash_left:,.0f}원 < 지정가 {limit:,}원)")
                continue
            qty = min(qty, cash_qty)
        try:  # 앞 주문을 내는 사이 다른 터미널에서 kill 했을 수 있다
            store.refresh_risk()
        except Exception as exc:  # noqa: BLE001
            give_up("risk_store_unavailable", f"위험 상태를 읽을 수 없음 — 주문 금지: {exc}")
            continue
        if store.risk.get("kill_switch") or store.risk.get("auto_enabled") is False:
            give_up("halted", f"비상정지: {store.risk.get('halt_reason') or ''}")
            continue
        h = state.account.holdings.get(code6(order.symbol)) or {}
        try:
            placed = mgr.submit(
                symbol=order.symbol,
                name=order.name,
                side=order.side,
                qty=qty,
                limit_price=limit,
                ref_price=ref,
                signal_price=order.price,
                holdings_before=int(h.get("quantity", 0)),
                avg_before=float(h.get("avg_price") or 0) or None,
                cycle_id=state.cycle_id,
                reason=reason_text,
                origin=ctx.origin,
            )
        except LiveOrderBlocked as exc:  # 실전 한도·점검 미통과(F-O9)
            give_up(exc.code, str(exc))
            continue
        coids.append(placed.client_order_id)
        trades.append(
            {
                "time": placed.created_at,
                "symbol": order.symbol,
                "name": order.name,
                "action": order.side,
                "quantity": qty,
                "price": float(limit),
                "ref_price": ref,
                "signal_price": order.price,
                "reason": reason_text,
                "status": placed.status,
                "client_order_id": placed.client_order_id,
                "kis_order_no": placed.kis_order_no,
                "message": placed.message,
                "type": "auto",
            }
        )
        if placed.status in (O.ACCEPTED, O.UNKNOWN):  # 접수됐거나 접수됐을 수 있음 → 일 주문 수·현금 점유
            gate.risk["orders_today"] = risk_guard.increment_orders_today(store)
            if order.side == "buy":
                cash_left -= qty * limit
        else:
            risk_guard.release_order_slot(store, slot_symbol(order.symbol, ctx.origin), order.side)
    gate.risk["skipped"] = [_public_skip(x) for x in gate.skipped]
    return Submission(trades, coids, session)


# ── 8. record ─────────────────────────────────────────────────────────────


_DECISION = {"buy": "BUY", "sell": "SELL"}


def _decision(item: ScoredSymbol) -> str:
    if item.error or item.action == "판단 불가":
        return "ERROR"
    if item.side in _DECISION:
        return _DECISION[item.side]
    return "HOLD" if item.action == "보유" else "NONE"


def _candidates(scores: Scores, plan: OrderPlan | None, gate: GateResult | None, sub: Submission | None) -> list[dict]:
    """PRD §4.9 candidates[] — 판단한 종목마다 규칙·ML·결정·수량·사이징·사유."""
    planned = {(o.symbol, o.side): o for o in (plan.orders if plan else [])}
    approved = {(o.symbol, o.side): o for o in (gate.approved if gate else [])}
    skipped = {(x["symbol"], x["side"]): x for x in (gate.skipped if gate else [])}
    traded = {(t["symbol"], t["action"]): t for t in (sub.trades if sub else []) if t.get("status") != "skipped"}
    out = []
    for i in scores.items:
        key = (i.symbol, i.side)
        p, a, sk, t = planned.get(key), approved.get(key), skipped.get(key), traded.get(key)
        sizing = (sk or {}).get("sizing") or (a.sizing if a else None) or (p.sizing if p else None)
        reasons = list(i.reasons[:6])
        if a is not None:
            reasons = list(a.reasons[:8])
        if sk is not None:
            reasons.append(f"생략({sk['reason']}): {sk['detail']}")
        qty = int(t["quantity"]) if t else 0
        out.append(
            {
                "symbol": i.symbol,
                "name": i.name,
                "price": i.price,
                "rule": {
                    "entry": i.entry,
                    "exit": i.exit,
                    "state": i.state,
                    "score": i.score,
                    "action": i.action,
                    "expr_values": {k: v for k, v in (i.basis or {}).items() if v is not None},
                },
                "ml": i.ml,
                "decision": _decision(i),
                "qty": qty,
                "sizing": sizing,
                "order": (
                    {
                        "client_order_id": t.get("client_order_id"),
                        "status": t.get("status"),
                        "limit_price": t.get("price"),
                    }
                    if t
                    else None
                ),
                "reasons": reasons,
            }
        )
    return out


def record(
    ctx: CycleContext,
    state: LoadedState,
    snap: MarketSnapshot | None = None,
    cand: Candidates | None = None,
    scores: Scores | None = None,
    plan: OrderPlan | None = None,
    gate: GateResult | None = None,
    sub: Submission | None = None,
) -> dict:
    """사이클 로그 저장 + 스냅샷 + 사후 일손실 점검.

    로그는 PRD §4.9 키(cycle_id·mode·spec_id·data·candidates·risk·orders·duration_ms·errors, 스키마
    docs/schema/cycle_log.schema.json)에 M0 호환 키(time·trades·signals·settings·account)를 함께 둔다.
    """
    s, store = ctx.settings, ctx.store
    spec_id = None
    if cand is not None and cand.spec is not None:
        spec_id = f"{cand.spec.id}@{cand.spec.version}"
    log: dict = {
        "schema_version": CYCLE_LOG_SCHEMA_VERSION,
        "cycle_id": state.cycle_id,
        "mode": s.run_mode,
        "spec_id": spec_id,
        "signal_mode": ctx.signal_mode,
        "dry_run": ctx.dry_run,
        "time": state.started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "data": {
            "source": s.market_data_source,
            "asof": ctx.asof.isoformat() if ctx.asof else None,
            "symbols": 0,
            "failed": [],
        },
        "candidates": [],
        "risk": {"skipped": [], "daily_pnl_pct": None, "halt": False},
        "orders": [],
        "duration_ms": 0,
        "errors": list(state.errors),
        "trades": [],
        "signals": [],
    }
    if state.skip_reason:
        log["skip_reason"] = state.skip_reason
    if state.confirm is not None:
        log["confirm"] = {k: v for k, v in state.confirm.items() if k != "errors"}

    def finish() -> dict:
        log["duration_ms"] = int((ctx.now().astimezone(UTC) - state.started_at).total_seconds() * 1000)
        store.append_cycle(log)
        return log

    if state.halted:
        log["risk"].update(halted=True, halt=True, reason=state.halt_reason)
        log["note"] = "비상 정지 상태 — 주문을 내지 않습니다. `resume --reason` 명령으로 해제하세요."
        return finish()
    if state.account_error:
        log["note"] = state.account_error
        log["skip_reason"] = "balance_unavailable"
    if snap is not None and state.skip_reason == "data_not_ready":
        log["data"].update(
            symbols=len(snap.indicators), failed=[{"symbol": e["symbol"], "error": e["error"]} for e in snap.errors]
        )
        log["note"] = state.errors[-1]
        return finish()
    if state.skip_reason == "preflight_failed":
        log["note"] = "사전 점검(preflight) 실패 — 실전 주문을 내지 않습니다."
        return finish()
    if state.account_error:
        return finish()
    if snap is not None:
        log["signals"].extend(snap.errors)
        log["data"]["symbols"] = len(snap.indicators)
        log["data"]["failed"] = [{"symbol": e["symbol"], "error": e["error"]} for e in snap.errors]
    if cand is not None:
        log["settings"] = {
            "mode": s.mode,
            "run_mode": s.run_mode,
            "signal_mode": ctx.signal_mode,
            "symbol_source": s.symbol_source,
            "market_data_source": s.market_data_source,
            "strategy": cand.strategy_log,
            "symbols": cand.symbols,
            "per_trade_budget": s.per_trade_budget,
            "buy_ratio": s.buy_ratio,
            "sell_ratio": s.sell_ratio,
        }
        if ctx.live:
            log["settings"]["position_source"] = "broker_balance"
        if cand.note:
            log["note"] = cand.note
    if gate is not None:
        log["risk"].update(gate.risk)
        log["risk"]["daily_pnl_pct"] = gate.risk.get("day_pnl_pct")
    if gate is not None and gate.halted:
        log["risk"]["halt"] = True
        finish()
        if not ctx.dry_run:
            _halt(ctx, gate.halt_reason or "일손실 한도", gate.risk.get("day_pnl_pct"))
        return log
    if scores is not None:
        log["signals"].extend(
            {
                "symbol": i.symbol,
                "name": i.name,
                "price": i.price,
                "action": i.action,
                "score": i.score,
                "reasons": i.reasons[:6],
                "error": i.error,
                "basis": i.basis,
                **({"state": i.state} if i.state is not None else {}),
                **({"ml": i.ml} if i.ml is not None else {}),
            }
            for i in scores.items
        )
        log["candidates"] = _candidates(scores, plan, gate, sub)
        if scores.ml and "settings" in log:
            log["settings"]["strategy"]["ml"] = scores.ml
    if plan is not None and plan.notes:
        log["plan_notes"] = plan.notes
    if gate is not None:
        submitted_skips = {
            (t["symbol"], t["action"]) for t in (sub.trades if sub else []) if t.get("status") == "skipped"
        }
        for sk in gate.skipped:
            if (sk["symbol"], sk["side"]) in submitted_skips:
                continue  # submit 단계 생략은 sub.trades 에 이미 있다
            log["trades"].append(
                {
                    "time": datetime.now(UTC).isoformat(),
                    "symbol": sk["symbol"],
                    "name": sk["name"],
                    "action": sk["side"],
                    "quantity": 0,
                    "price": sk["price"],
                    "reason": f"[위험관리] {sk['detail']}",
                    "status": "skipped",
                    "type": "risk",
                }
            )
    if sub is not None:
        log["trades"].extend(sub.trades)
        log["orders"] = list(sub.orders)
        if sub.session:
            log["session"] = sub.session
    if not ctx.dry_run and cand is not None and cand.spec is not None and scores is not None:
        _update_stop_blocked(store, scores, sub)

    if ctx.live and state.account is not None:
        a = state.account
        initial = store.initial
        log["account"] = {
            "source": "broker",
            "environment": a.environment,
            "initial_capital": initial,
            "cash_balance": round(a.cash, 2),
            "holdings_value": round(a.holdings_value, 2),
            "total_equity": round(a.total_eval, 2),
            "pnl_pct": round((a.total_eval / initial - 1) * 100, 2) if initial > 0 else None,
            "bot_positions": state.positions,
        }
    else:
        prices = snap.prices if snap is not None else {}
        log["account"] = store.account_summary(prices)
    total = log["account"]["total_equity"]
    if gate is not None:
        after = risk_guard.daily_pnl_pct(gate.start_equity, total)
        log["risk"].update({"equity": round(total, 2), "day_pnl_pct": after, "daily_pnl_pct": after})
    finish()
    if not ctx.dry_run:
        snapshot_risk = {k: (log.get("risk") or {}).get(k) for k in ("day_start_equity", "day_pnl_pct", "orders_today")}
        positions = None
        if ctx.live and state.account is not None:
            snapshot_risk["environment"] = ctx.orders.env
            snapshot_risk["reconcile"] = ctx.orders.reconcile(state.account)
            positions = {
                k: {kk: h[kk] for kk in ("quantity", "avg_price", "current_price") if kk in h}
                for k, h in state.account.holdings.items()
            }
        store.record_snapshot(
            ctx.now().astimezone(KST).date().isoformat(), log["account"], snapshot_risk, positions=positions
        )
        if gate is not None and risk_guard.daily_loss_breached(
            gate.start_equity, total, state.limits.daily_loss_limit_pct
        ):
            after = risk_guard.daily_pnl_pct(gate.start_equity, total)
            _halt(ctx, f"일손실 한도 초과(체결 후): 당일 {after:+.2f}% ≤ -{state.limits.daily_loss_limit_pct}%", after)
    return log


def _update_stop_blocked(store: Store, scores: Scores, sub: Submission | None) -> None:
    """손절로 판 종목은 상태가 0 으로 돌아올 때까지 재진입 금지(엔진 blocked 규칙과 같음)."""
    blocked = dict(store.risk.get("stop_blocked") or {})
    sold = {
        t["symbol"] for t in (sub.trades if sub else []) if t.get("action") == "sell" and t.get("status") == "filled"
    }
    for item in scores.items:
        if item.state == 0:
            blocked.pop(item.symbol, None)
        if item.symbol in sold and item.reasons and item.reasons[-1].startswith("손절") and item.state == 1:
            blocked[item.symbol] = True
    if blocked != (store.risk.get("stop_blocked") or {}):
        store.risk["stop_blocked"] = blocked
        store.save()


def _halt(ctx: CycleContext, reason: str, day_pnl_pct: float | None) -> None:
    """일손실 한도 → 비상정지(F-C4): kill switch + 자동매매 OFF + live 면 미체결 전량 취소 요청 + 알림."""
    from .halt import emergency_halt

    notifier = ctx.orders.notifier if ctx.orders is not None else build_notifier(ctx.settings, ctx.store)
    emergency_halt(ctx.store, ctx.orders, reason, source="daily_loss", day_pnl_pct=day_pnl_pct, notifier=notifier)


def signal_asof(now: datetime, cal: KrxCalendar, data_ready=None) -> date | None:
    """live 신호 기준일: 오늘이 거래일이고 종가 확정 시각(report_at, 기본 15:40) 이후면 오늘, 아니면 직전 거래일(F-C2)."""
    n = now.astimezone(KST)
    ready = data_ready or datetime.strptime("15:40", "%H:%M").time()
    try:
        if cal.is_trading_day(n.date()) and n.time() >= ready:
            return n.date()
    except ValueError:
        return None
    return cal.previous_trading_day(n.date())


# ── 묶음 ──────────────────────────────────────────────────────────────────


class Cycle:
    """단계 함수를 차례로 부르는 얇은 묶음. 각 단계 결과는 last_stages 에 남는다(디버그·테스트용)."""

    def __init__(
        self,
        settings: Settings,
        store: Store | None = None,
        market: MarketData | None = None,
        broker=None,
        signal_mode: str | None = None,
        models_root: Path | None = None,
        *,
        order_cfg: OrderConfig | None = None,
        calendar: KrxCalendar | None = None,
        clock: Callable[[], datetime] | None = None,
        orders: OrderManager | None = None,
        core: RebalanceConfig | None = None,
    ):
        self.settings = settings.clamped()
        if self.settings.aggressive:
            raise ValueError("공격 모드는 분해 사이클에서 지원하지 않습니다(PRD D9 1차 제외).")
        self.store = store or Store(self.settings.db_path, self.settings.user_id, self.settings.initial_capital)
        self.market = market or MarketData(self.settings, build_market_client(self.settings))
        self.broker = broker if broker is not None else build_broker(self.settings)
        self.signal_mode = signal_mode or self.settings.signal_mode
        if self.signal_mode not in SIGNAL_MODES:
            raise ValueError(f"알 수 없는 signal_mode: {self.signal_mode}")
        self.models_root = models_root
        self.last_stages: dict = {}
        self.order_cfg = order_cfg
        self.calendar = calendar
        self.clock = clock
        self.orders = orders
        if self.orders is None and self.settings.mode == "live" and self.broker is not None:
            self.order_cfg = self.order_cfg or OrderConfig.load(self.settings.orders_config_path)
            self.orders = OrderManager(
                self.store,
                self.broker,
                self.order_cfg,
                notifier=build_notifier(self.settings, self.store),
                clock=clock,
                live_guard=LiveGuard(
                    self.settings, self.store, signal_mode=self.signal_mode, models_root=self.models_root
                ),
            )

        self.core = core
        if self.core is None and self.orders is not None:
            self.core = load_rebalance_config()

    def run_cycle(self, dry_run: bool = False) -> dict:
        asof = None
        if self.orders is not None:
            self.calendar = self.calendar or load_calendar(self.settings.holidays_path)
            cfg = self.order_cfg or self.orders.cfg
            asof = signal_asof((self.clock or (lambda: datetime.now(UTC)))(), self.calendar, cfg.report_at)
        ctx = CycleContext(
            self.settings,
            self.store,
            self.market,
            self.broker,
            dry_run,
            self.signal_mode,
            self.models_root,
            orders=self.orders,
            calendar=self.calendar,
            order_cfg=self.order_cfg,
            asof=asof,
            clock=self.clock,
            core=self.core,
        )
        st = load_state(ctx)
        self.last_stages = {"state": st}
        if st.halted or st.account_error:
            return record(ctx, st)
        if ctx.live and self.orders.env == "real" and not dry_run:  # M6: 사전 점검 실패 = 실전 사이클 거부
            guard = self.orders.live_guard
            failed = guard.begin(ctx.now()) if guard is not None else ["실전 안전 점검(LiveGuard) 없음"]
            if failed:
                st.errors.extend(f"사전 점검 실패 — {x}" for x in failed)
                st.skip_reason = "preflight_failed"
                self.orders.notifier.alert("preflight_failed", "실전 사이클 거부: " + " / ".join(failed))
                return record(ctx, st)
        snap = collect_data(ctx)
        if ctx.live and len(snap.errors) * 2 > len(QUANT_STOCKS):
            # 절반 넘는 종목의 기준일 종가가 없다 = 데이터 원천 문제(전일 종가 미확정) → 이번 사이클 주문 보류
            st.errors.append(
                f"기준일 {ctx.asof} 종가 미확정·조회 실패 {len(snap.errors)}/{len(QUANT_STOCKS)}종목 — 주문 보류"
            )
            st.skip_reason = "data_not_ready"
            self.last_stages.update(snap=snap)
            return record(ctx, st, snap)
        cand = build_candidates(ctx, st, snap)
        scores = score(ctx, st, snap, cand)
        plan = plan_orders(ctx, st, scores, cand, snap)
        gate = risk_gate(ctx, st, snap, plan)
        sub = None if gate.halted else submit(ctx, st, gate)
        self.last_stages.update(snap=snap, cand=cand, scores=scores, plan=plan, gate=gate, sub=sub)
        return record(ctx, st, snap, cand, scores, plan, gate, sub)

    def run_loop(self, max_cycles: int | None = None, dry_run: bool = False, market_hours_only: bool = False) -> None:
        """M0 run_loop 과 같은 주기 루프(장 시간 옵션, 비상 정지 시 종료)."""
        from .auto_trade import summarize

        s = self.settings
        logger.info(
            "자동매매 루프 시작 — %d초 주기 / mode=%s / 시세=%s / signal_mode=%s",
            s.cycle_sec,
            s.mode,
            s.market_data_source,
            self.signal_mode,
        )
        count = 0
        try:
            while max_cycles is None or count < max_cycles:
                count += 1
                if market_hours_only and not is_krx_market_open():
                    logger.info("[%d] 장 운영시간 외 — 사이클 생략", count)
                else:
                    log = self.run_cycle(dry_run=dry_run)
                    summarize(log, prefix=f"[{count}] ")
                    if log.get("risk", {}).get("halted"):
                        logger.warning("비상 정지로 루프를 종료합니다")
                        return
                if max_cycles is not None and count >= max_cycles:
                    return
                time.sleep(s.cycle_sec)
        except KeyboardInterrupt:
            logger.info("중단(Ctrl-C) — 상태는 %s 에 저장되어 있습니다", s.db_path)
