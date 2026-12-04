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
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .. import strategy as legacy_strategy
from ..broker import BrokerError, build_broker, build_market_client
from ..config import Settings
from ..data.market_data import MarketData, is_krx_market_open
from ..data.panel import panel_from_candles
from ..data.universe import QUANT_STOCKS, STOCK_MAP
from ..features.formula import FormulaError, frame_from_panel
from ..features.indicators import quant_indicators, signal_basis
from ..risk import risk_guard
from ..store import Store
from ..strategy import signal as spec_signal
from ..strategy.spec import SpecError, StrategySpec, latest_approved

logger = logging.getLogger(__name__)

BUY_ACTIONS = ("강력 매수", "매수")
SELL_ACTIONS = ("강력 매도", "매도")
SIGNAL_MODES = ("spec", "custom", "legacy")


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


@dataclass
class LoadedState:
    cycle_id: str
    started_at: datetime
    limits: risk_guard.RiskLimits
    halted: bool
    halt_reason: str | None
    positions: dict[str, dict]
    stop_blocked: dict[str, bool]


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


@dataclass
class Scores:
    items: list[ScoredSymbol]
    ml: dict = field(default_factory=dict)  # 모델 정보·경고(사이클 로그 settings.strategy.ml)


@dataclass
class PlannedOrder:
    symbol: str
    name: str
    side: str
    qty: int
    price: float
    reasons: list[str]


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


@dataclass
class Submission:
    trades: list[dict]


# ── 1. load_state ─────────────────────────────────────────────────────────


def load_state(ctx: CycleContext) -> LoadedState:
    store = ctx.store
    started_at = datetime.now(UTC)
    limits = risk_guard.RiskLimits.from_settings(ctx.settings, store)
    return LoadedState(
        cycle_id=store.new_cycle_id(started_at),
        started_at=started_at,
        limits=limits,
        halted=limits.kill_switch,
        halt_reason=(store.risk.get("halt_reason") or "비상 정지 스위치 ON") if limits.kill_switch else None,
        positions=store.positions(),
        stop_blocked=dict(store.risk.get("stop_blocked") or {}),
    )


# ── 2. collect_data ───────────────────────────────────────────────────────


def collect_data(ctx: CycleContext) -> MarketSnapshot:
    """유니버스 전체의 일봉·지표·현재가. 데이터를 못 받은 종목은 '판단 불가'."""
    indicators: dict[str, dict] = {}
    candles: dict[str, list[dict]] = {}
    prices: dict[str, float] = {}
    errors: list[dict] = []
    for stock in QUANT_STOCKS:
        symbol = stock["symbol"]
        try:
            data = ctx.market.daily_candles(symbol)
            rows = data.get("candles") or []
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
                basis=signal_basis(ind),
                state=st,
                sell_ratio=1.0,  # 상태 신호 청산은 전량(백테스트 엔진과 같음)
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
        }


# ── 5. plan_orders ────────────────────────────────────────────────────────


def plan_orders(ctx: CycleContext, state: LoadedState, scores: Scores, cand: Candidates) -> OrderPlan:
    """수량 산정(1회 예산 × buy_ratio, ATR 사이징은 M5). spec 모드는 매도 먼저, 매수는 점수 순·빈자리만큼."""
    s = ctx.settings
    store = ctx.store
    if cand.spec is None:  # M0 와 같은 순서: 종목 순서대로 매수/매도
        orders = []
        for item in scores.items:
            if item.side == "buy":
                qty = max(1, int(s.per_trade_budget * s.buy_ratio / item.price))
                orders.append(PlannedOrder(item.symbol, item.name, "buy", qty, item.price, item.reasons))
            elif item.side == "sell":
                held = store.position(item.symbol)
                if not held:
                    continue
                ratio = s.sell_ratio if item.sell_ratio is None else item.sell_ratio
                q = int(held["quantity"])
                qty = q if ratio >= 1.0 else max(1, int(q * ratio))
                orders.append(PlannedOrder(item.symbol, item.name, "sell", qty, item.price, item.reasons))
        return OrderPlan(orders)

    spec = cand.spec
    sells = [i for i in scores.items if i.side == "sell" and store.position(i.symbol)]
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
    orders = [
        PlannedOrder(i.symbol, i.name, "sell", int(store.position(i.symbol)["quantity"]), i.price, i.reasons)
        for i in sells
    ]
    notes = []
    for i in ordered[:slots]:
        qty = max(1, int(s.per_trade_budget * s.buy_ratio / i.price))
        reasons = list(i.reasons)
        if combined.use != "off":
            rank = combined.ranks.get(i.symbol)
            reasons.append(f"ML 순위 {rank}/{len(combined.ranks)}" if rank else "ML 점수 없음")
        w = combined.weights.get(i.symbol, 1.0)
        if combined.use == "weight":
            qty = max(1, int(qty * w))
            reasons.append(f"ML 수량 계수 {w:.2f}")
        orders.append(PlannedOrder(i.symbol, i.name, "buy", qty, i.price, reasons))
    buys = ordered
    if len(buys) > slots:
        notes.append(
            f"매수 후보 {len(buys)}개 중 빈자리 {slots}개만 주문(max_symbols={spec.position_sizing.max_symbols})"
        )
    return OrderPlan(orders, notes)


# ── 6. risk_gate ──────────────────────────────────────────────────────────


def risk_gate(ctx: CycleContext, state: LoadedState, snap: MarketSnapshot, plan: OrderPlan) -> GateResult:
    """일손실 한도(사전) → 주문별 일 주문 수·종목 비중·쿨다운. 주문 순서대로 앞 주문이 체결된다고 보고 누적한다."""
    store, limits = ctx.store, state.limits
    _cash, equity_now, position_values = store.equity(snap.prices)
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
    if risk_guard.daily_loss_breached(start_equity, equity_now, limits.daily_loss_limit_pct):
        reason = f"일손실 한도 초과: 당일 {day_pnl:+.2f}% ≤ -{limits.daily_loss_limit_pct}%"
        risk.update(halted=True, reason=reason)
        return GateResult(
            [], [], risk, halted=True, halt_reason=reason, position_values=position_values, start_equity=start_equity
        )

    approved: list[PlannedOrder] = []
    skipped: list[dict] = []
    projected = orders_today
    for order in plan.orders:
        if limits.max_orders_per_day > 0 and projected >= limits.max_orders_per_day:
            skipped.append(_skip(order, f"일 주문 수 한도 {limits.max_orders_per_day}건 도달"))
            continue
        qty, note = order.qty, None
        if order.side == "buy":
            qty, note = risk_guard.cap_buy_quantity(
                qty, order.price, position_values.get(order.symbol, 0.0), equity_now, limits.max_position_pct
            )
            if qty <= 0:
                skipped.append(_skip(order, note or "위험관리 규칙"))
                continue
        if not ctx.dry_run and not risk_guard.acquire_order_slot(store, order.symbol, order.side, limits.cooldown_min):
            skipped.append(_skip(order, f"중복 주문 방지: {limits.cooldown_min}분 내 동일 종목·방향 주문 존재"))
            continue
        reasons = [*order.reasons, f"위험관리: {note}"] if note and order.side == "buy" else order.reasons
        approved.append(PlannedOrder(order.symbol, order.name, order.side, qty, order.price, reasons))
        projected += 1
    risk["skipped"] = [{k: v for k, v in s.items() if k != "price"} for s in skipped]
    return GateResult(approved, skipped, risk, position_values=position_values, start_equity=start_equity)


def _skip(order: PlannedOrder, reason: str) -> dict:
    return {"symbol": order.symbol, "name": order.name, "side": order.side, "reason": reason, "price": order.price}


# ── 7. submit ─────────────────────────────────────────────────────────────


def submit(ctx: CycleContext, state: LoadedState, gate: GateResult) -> Submission:
    """가상 장부 체결(+ live 면 브로커 주문). 미체결이면 쿨다운 슬롯 반환."""
    s, store = ctx.settings, ctx.store
    trades: list[dict] = []
    for order in gate.approved:
        reason_text = f"[{s.mode}] " + " | ".join(str(r) for r in order.reasons)
        if ctx.dry_run:
            trades.append(
                {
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
            )
            continue
        trade = store.execute_trade(
            order.symbol, order.name, order.side, order.price, order.qty, reason_text, cycle_id=state.cycle_id
        )
        trades.append({**trade, "type": "auto"})
        if trade.get("status") != "filled":
            risk_guard.release_order_slot(store, order.symbol, order.side)
            continue
        gate.risk["orders_today"] = risk_guard.increment_orders_today(store)
        executed = int(trade.get("quantity") or order.qty)
        delta = order.price * executed
        pv = gate.position_values
        pv[order.symbol] = max(0.0, pv.get(order.symbol, 0.0) + (delta if order.side == "buy" else -delta))
        live = _place_live_order(ctx, order.symbol, order.side, executed, order.price)
        if live:
            trades[-1]["live_order"] = live
    return Submission(trades)


def _place_live_order(ctx: CycleContext, symbol: str, side: str, qty: int, price: float) -> dict | None:
    """M0 place_live_order 와 같다. build_broker 가 실전 KIS 를 거부하므로 여기까지 오는 것은 mock·KIS 모의뿐."""
    s = ctx.settings
    if s.mode != "live" or ctx.broker is None or qty <= 0:
        return None
    if s.kis_enforce_market_hours and not is_krx_market_open():
        return {"status": "skipped", "reason": "market_closed"}
    try:
        return ctx.broker.place_order(symbol, side, qty, price, order_type="LIMIT")
    except (BrokerError, Exception) as exc:
        logger.warning("실주문 실패 (%s %s x%d): %s", side, symbol, qty, exc)
        return {"status": "error", "error": str(exc)}


# ── 8. record ─────────────────────────────────────────────────────────────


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
    """사이클 로그 저장 + 스냅샷 + 사후 일손실 점검. M0 cycle_log 와 같은 키를 쓴다."""
    s, store = ctx.settings, ctx.store
    log: dict = {
        "cycle_id": state.cycle_id,
        "time": state.started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "trades": [],
        "signals": [],
        "dry_run": ctx.dry_run,
        "signal_mode": ctx.signal_mode,
    }
    if state.halted:
        log["risk"] = {"halted": True, "reason": state.halt_reason}
        log["note"] = "비상 정지 상태 — 주문을 내지 않습니다. `resume` 명령으로 해제하세요."
        store.append_cycle(log)
        return log
    if snap is not None:
        log["signals"].extend(snap.errors)
    if cand is not None:
        log["settings"] = {
            "mode": s.mode,
            "signal_mode": ctx.signal_mode,
            "symbol_source": s.symbol_source,
            "market_data_source": s.market_data_source,
            "strategy": cand.strategy_log,
            "symbols": cand.symbols,
            "per_trade_budget": s.per_trade_budget,
            "buy_ratio": s.buy_ratio,
            "sell_ratio": s.sell_ratio,
        }
        if cand.note:
            log["note"] = cand.note
    if gate is not None:
        log["risk"] = gate.risk
    if gate is not None and gate.halted:
        store.append_cycle(log)
        if not ctx.dry_run:
            _halt(store, gate.halt_reason or "일손실 한도", gate.risk.get("day_pnl_pct"))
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
        if scores.ml and "settings" in log:
            log["settings"]["strategy"]["ml"] = scores.ml
    if plan is not None and plan.notes:
        log["plan_notes"] = plan.notes
    if gate is not None:
        for sk in gate.skipped:
            log["trades"].append(
                {
                    "time": datetime.now(UTC).isoformat(),
                    "symbol": sk["symbol"],
                    "name": sk["name"],
                    "action": sk["side"],
                    "quantity": 0,
                    "price": sk["price"],
                    "reason": f"[위험관리] {sk['reason']}",
                    "status": "skipped",
                    "type": "risk",
                }
            )
    if sub is not None:
        log["trades"].extend(sub.trades)
    if not ctx.dry_run and cand is not None and cand.spec is not None and scores is not None:
        _update_stop_blocked(store, scores, sub)

    prices = snap.prices if snap is not None else {}
    log["account"] = store.account_summary(prices)
    total = log["account"]["total_equity"]
    if gate is not None:
        after = risk_guard.daily_pnl_pct(gate.start_equity, total)
        log["risk"].update({"equity": round(total, 2), "day_pnl_pct": after})
    store.append_cycle(log)
    if not ctx.dry_run:
        store.record_snapshot(
            datetime.now(risk_guard.KST).date().isoformat(),
            log["account"],
            {k: (log.get("risk") or {}).get(k) for k in ("day_start_equity", "day_pnl_pct", "orders_today")},
        )
        if gate is not None and risk_guard.daily_loss_breached(
            gate.start_equity, total, state.limits.daily_loss_limit_pct
        ):
            after = risk_guard.daily_pnl_pct(gate.start_equity, total)
            _halt(
                store,
                f"일손실 한도 초과(체결 후): 당일 {after:+.2f}% ≤ -{state.limits.daily_loss_limit_pct}%",
                after,
            )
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


def _halt(store: Store, reason: str, day_pnl_pct: float | None) -> None:
    risk_guard.halt(store, reason)
    logger.warning(
        "자동매매 비상 정지: %s (당일 %s)", reason, f"{day_pnl_pct:+.2f}%" if day_pnl_pct is not None else "-"
    )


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

    def run_cycle(self, dry_run: bool = False) -> dict:
        ctx = CycleContext(
            self.settings, self.store, self.market, self.broker, dry_run, self.signal_mode, self.models_root
        )
        st = load_state(ctx)
        self.last_stages = {"state": st}
        if st.halted:
            return record(ctx, st)
        snap = collect_data(ctx)
        cand = build_candidates(ctx, st, snap)
        scores = score(ctx, st, snap, cand)
        plan = plan_orders(ctx, st, scores, cand)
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
