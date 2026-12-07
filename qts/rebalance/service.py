# 출처: lumina-invest app/services/rebalance.py @ 3459717 (트리거 4종, 제안 → 승인 흐름)
# 변경:
#   R1 체결 전 보유만 보고 다시 주문하던 것 → 열린 주문을 보유에 반영, 진행 중·미확인 주문이 있으면 새 제안 금지, 실행 후 쿨다운
#   R2 매도·매수를 한꺼번에 내던 것 → 매도가 모두 끝난(체결·취소·거부) 뒤 실제 코어 현금으로 매수를 다시 계산
#   R3 섹터에서 고른 미보유 종목의 시세가 빠지던 것 → 목표 종목 전부 현재가 조회
#   R5 주문 직후(체결 전) 잔고를 '실행 후 비중'으로 저장하던 것 → 주문이 모두 끝난 뒤 저장
#   R7 비용을 빼고 계산하던 것 → 수수료·세금·슬리피지 반영, 허용 오차 밴드
#   섹터 목표(SECTOR:…) 대신 종목 목표만 둔다. 목표 비중은 weights.py 가 정한다. 실주문은 risk_gate·submit 단계를 그대로 쓴다.
"""리밸런싱 코어 실행기.

    제안(proposed) ─승인▶ placing_sells ▶ selling ─매도 종료▶ placing_buys ▶ buying ─매수 종료▶ done / incomplete / failed
         ├─ rejected(사용자 거절)
         └─ expired(유효 시간 지남)

상태는 DB 에서 조건부로 바꾸므로(UPDATE … WHERE status = 이전 상태) run-day 와 CLI 가 동시에 돌아도 한쪽만 주문한다.
placing_* 에서 프로세스가 죽으면 주문을 다시 내지 않고, 이미 나간 주문만 보고 다음 단계로 넘어간다.
한 번의 리밸런스는 하루 안에 끝낸다(KRX 당일 주문). 날이 바뀌면 남은 매수 없이 마감한다.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from ..backtest.costs import CostSettings, calculate_trade, fill_price, load_costs, maximum_buy_quantity
from ..broker import orders as O
from ..calendar import KST, load_calendar, market_state
from ..data.universe import name_of
from ..engine import cycle as C
from ..engine.execution import REBALANCE
from ..risk import risk_guard
from .sleeve import RebalanceConfig, Sleeve, build_sleeve
from .weights import target_weights

logger = logging.getLogger(__name__)

PLACING = ("placing_sells", "placing_buys")
ACTIVE = ("placing_sells", "selling", "placing_buys", "buying")
TRIGGERS = ("TIME", "DRIFT", "CASHFLOW", "MANUAL")
MIN_OBS = 60
STALE_PLACING = timedelta(minutes=10)


class RebalanceError(Exception):
    pass


@dataclass
class CoreSnapshot:
    """코어 몫의 현재 상태. effective = 보유 + 미체결 매수 − 미체결 매도(R1). 비중은 % (현금 포함 합 100)."""

    sleeve: Sleeve
    prices: dict[str, float]
    held: dict[str, int]
    effective: dict[str, int]
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def nav(self) -> float:
        return self.sleeve.cash + sum(q * self.prices[s] for s, q in self.held.items())

    def weight(self, symbol: str, *, filled_only: bool = False) -> float:
        q = (self.held if filled_only else self.effective).get(symbol, 0)
        return q * self.prices.get(symbol, 0.0) / self.nav * 100 if self.nav > 0 else 0.0

    def weights(self, symbols) -> dict[str, float]:
        """체결된 수량 기준 비중(이력 저장용)."""
        out = {s: round(self.weight(s, filled_only=True), 4) for s in sorted({*symbols, *self.held})}
        out["CASH"] = round(100 - sum(out.values()), 4)
        return out


def max_drift(snap: CoreSnapshot, targets: dict[str, float]) -> float:
    return max((abs(snap.weight(s) - targets.get(s, 0.0)) for s in {*targets, *snap.held}), default=0.0)


def plan_orders(
    snap: CoreSnapshot,
    targets: dict[str, float],
    cfg: RebalanceConfig,
    costs: CostSettings,
    day: date,
    *,
    blocked: dict[str, str] | None = None,
) -> tuple[list[dict], dict[str, str]]:
    """목표 비중(%)과의 차이 → 주문(매도 먼저, 매수는 부족분이 큰 순). 반환 (주문, 종목 → 생략 사유).

    밴드 안(|현재 − 목표| ≤ band_pct)이면 주문하지 않는다. 목표에서 빠진 종목(0%)은 밴드와 상관없이 전량 판다.
    """
    nav = snap.nav
    sells, buys, skipped = [], [], dict(blocked or {})
    if nav <= 0:
        return [], {"*": "코어 몫 자산이 0 이하"}
    for s in sorted({*targets, *snap.effective}):
        target, current = targets.get(s, 0.0), snap.weight(s)
        diff = target - current
        leaving = target == 0 and snap.effective.get(s, 0) > 0
        if s in skipped or (abs(diff) <= cfg.band_pct and not leaving):
            continue
        price = snap.prices.get(s)
        if not price:
            skipped[s] = snap.errors.get(s, "현재가 없음")
            continue
        gap = abs(diff) / 100 * nav
        qty = snap.effective[s] if leaving else int(gap // price)
        if qty <= 0 or (qty * price < cfg.min_order_krw and not leaving):
            skipped[s] = f"차액 {gap:,.0f}원 — 1주 값 또는 최소 주문 금액 미만"
            continue
        side = "sell" if diff < 0 or leaving else "buy"
        (sells if side == "sell" else buys).append(
            {"symbol": s, "name": name_of(s), "side": side, "qty": qty, "price": price, "_gap": gap}
        )
    cash = Decimal(str(snap.sleeve.cash)) - Decimal(str(snap.sleeve.open_buy))
    out = []
    for o in sells + sorted(buys, key=lambda x: -x["_gap"]):
        o.pop("_gap")
        px = Decimal(str(o["price"]))
        if o["side"] == "buy":
            room = maximum_buy_quantity(
                max(cash, Decimal(0)), fill_price(px, "buy", costs.slippage_rate), costs.commission_rate
            )
            o["qty"] = min(o["qty"], room)
            if o["qty"] <= 0 or o["qty"] * o["price"] < cfg.min_order_krw:
                skipped[o["symbol"]] = "코어 현금 부족"
                continue
        tax = costs.sell_tax_rate_for(o["symbol"], day) if o["side"] == "sell" else None
        t = calculate_trade(px, o["qty"], o["side"], costs, tax)
        cash += t["cash_change"]
        o.update(amount=round(o["qty"] * o["price"], 2), fee=int(t["fee"]), tax=int(t["tax"]))
        out.append(o)
    return out, skipped


def _period_key(d: date, period: str) -> str:
    if period == "monthly":
        return f"{d.year}-{d.month:02d}"
    return f"{d.year}Q{(d.month - 1) // 3 + 1}" if period == "quarterly" else str(d.year)


class Rebalancer:
    """`cycle`(qts.engine.cycle.Cycle)의 설정·저장소·시세·주문 계층을 같이 쓴다."""

    def __init__(self, cycle: C.Cycle, cfg: RebalanceConfig | None = None):
        if cycle.orders is None:
            raise RebalanceError("리밸런싱은 live 모드(--mode live, 브로커 mock 또는 KIS 모의)에서만 돕니다")
        self.cycle = cycle
        self.cfg = cfg or cycle.core
        self.orders = cycle.orders
        self.store = cycle.store
        self.env = self.orders.env
        if not self.cfg.active(self.env):
            raise RebalanceError(
                f"리밸런싱이 꺼져 있습니다(환경 {self.env}) — config/rebalance.json 의 capital_krw·environments 확인"
            )
        self.cal = cycle.calendar or load_calendar(cycle.settings.holidays_path)
        self.costs = load_costs(cycle.settings.costs_path)
        self.clock = cycle.clock or (lambda: datetime.now(UTC))

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    def today(self) -> date:
        return self.now().astimezone(KST).date()

    # ── DB ──────────────────────────────────────────────────────────────
    def runs(self, *statuses: str) -> list[dict]:
        sql = "SELECT * FROM rebalance_runs WHERE user_id = ? AND environment = ?"
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
        rows = self.store.conn.execute(sql + " ORDER BY id", (self.store.user_id, self.env, *statuses))
        return [
            {**dict(r), **{k: json.loads(r[k]) if r[k] else None for k in ("before", "target", "after", "plan")}}
            for r in rows
        ]

    def get(self, run_id: int) -> dict:
        run = next((r for r in self.runs() if r["id"] == int(run_id)), None)
        if run is None:
            raise RebalanceError(f"리밸런스 #{run_id} 가 없습니다(환경 {self.env})")
        return run

    def _move(self, run_id: int, src: str, dst: str, **fields) -> bool:
        """상태를 src → dst 로. 다른 프로세스가 먼저 바꿨으면 False."""
        fields = {"status": dst, "updated_at": O.now_iso(self.now()), **fields}
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.store.conn:
            cur = self.store.conn.execute(
                f"UPDATE rebalance_runs SET {sets} WHERE id = ? AND status = ?", (*fields.values(), run_id, src)
            )
        if cur.rowcount == 1:
            self.store.log_event("rebalance", {"id": run_id, "from": src, "to": dst, "note": fields.get("note", "")})
        return cur.rowcount == 1

    def run_orders(self, run_id: int) -> list[O.Order]:
        return [o for o in self.orders.book.list() if o.cycle_id == f"rebalance#{run_id}"]

    def active(self) -> dict | None:
        rows = self.runs(*ACTIVE)
        return rows[0] if rows else None

    def pending(self) -> dict | None:
        """유효한 제안(유효 시간이 지난 것은 expired 로 바꾼다)."""
        limit = timedelta(hours=self.cfg.proposal_valid_hours)
        for r in self.runs("proposed"):
            if self.now() - datetime.fromisoformat(r["created_at"]) <= limit:
                return r
            self._move(r["id"], "proposed", "expired", finished_at=O.now_iso(self.now()))
        return None

    # ── 계산 ────────────────────────────────────────────────────────────
    def targets(self) -> dict[str, float]:
        """종목 → 목표 비중 %. 합 = invest_pct(≤ 100), 나머지는 현금."""
        cfg = self.cfg
        if cfg.invest_pct == 0:  # 코어를 비우는 방법: invest_pct 0 → 전량 매도 제안
            return dict.fromkeys(cfg.symbols, 0.0)
        order_cfg = self.cycle.order_cfg or self.orders.cfg
        asof = C.signal_asof(self.now(), self.cal, order_cfg.report_at)
        closes = {}
        for s in cfg.symbols:
            try:
                rows = self.cycle.market.daily_candles(s).get("candles") or []
            except Exception as exc:
                raise RebalanceError(f"{s} 일봉 조회 실패: {exc}") from exc
            closes[s] = pd.Series(
                {C.candle_date(r): float(r["close"]) for r in rows if asof is None or C.candle_date(r) <= asof}
            )
        rets = pd.DataFrame(closes).sort_index().pct_change(fill_method=None).tail(cfg.lookback_days).dropna()
        if len(rets) < max(MIN_OBS, 2 * len(cfg.symbols)):
            raise RebalanceError(f"함께 쓸 수 있는 수익률이 {len(rets)}일뿐이라 목표 비중을 정하지 않습니다")
        try:
            w = target_weights(cfg.method, np.cov(rets.to_numpy(), rowvar=False), max_weight=cfg.max_weight_pct / 100)
        except ValueError as exc:
            raise RebalanceError(f"목표 비중 계산 실패: {exc}") from exc
        return {s: round(float(x) * cfg.invest_pct, 4) for s, x in zip(cfg.symbols, w, strict=True)}

    def snapshot(self, account=None, extra_symbols=()) -> CoreSnapshot:
        account = account or self.orders.account()
        sleeve = build_sleeve(self.orders, self.cfg, account, self.costs)
        held = {s: p["quantity"] for s, p in sleeve.positions.items()}
        effective = dict(held)
        for o in self.orders.book.list((*O.OPEN, O.LOST)):
            if o.origin == REBALANCE and (o.status != O.LOST or not o.extra.get("resolved")):
                effective[o.symbol] = effective.get(o.symbol, 0) + (o.remaining if o.side == "buy" else -o.remaining)
        prices, errors = {}, {}
        for s in sorted({*self.cfg.symbols, *extra_symbols, *effective}):  # R3: 미보유 종목도 현재가를 묻는다
            px = 0.0
            try:
                px = float(self.cycle.market.quote(s).get("price") or 0)
            except Exception as exc:  # noqa: BLE001
                errors[s] = f"현재가 조회 실패: {exc}"
            prices[s] = px or float((sleeve.positions.get(s) or {}).get("current_price") or 0)
        unpriced = [s for s in held if not prices[s]]
        if unpriced:
            raise RebalanceError(f"보유 종목 현재가를 몰라 비중을 계산할 수 없습니다: {unpriced}")
        return CoreSnapshot(sleeve, prices, held, {s: max(0, q) for s, q in effective.items()}, errors)

    def _busy_symbols(self) -> dict[str, str]:
        """열린 주문(전략 주문 포함)이 있는 종목. 같은 계좌에서 엇갈린 주문과 체결 추정 혼선을 피한다."""
        return {o.symbol: f"열린 주문 있음({o.client_order_id})" for o in self.orders.book.list(O.OPEN)}

    # ── 트리거·제안 ─────────────────────────────────────────────────────
    def blocked_reason(self, trigger: str) -> str | None:
        """새 제안을 만들면 안 되는 이유(R1)."""
        if r := self.active():
            return f"리밸런스 #{r['id']} 진행 중({r['status']})"
        if r := self.pending():
            return f"처리하지 않은 제안 #{r['id']} 이 있음"
        for o in self.orders.book.list((*O.OPEN, O.LOST)):
            if o.origin == REBALANCE and (o.status != O.LOST or not o.extra.get("resolved")):
                return f"끝나지 않은 코어 주문이 있음: {o.client_order_id} {o.status}"
        if trigger != "MANUAL" and self.cfg.cooldown_days > 0:
            decided = [r["approved_at"] or r["finished_at"] for r in self.runs() if r["approved_at"] or r["status"] == "rejected"]  # fmt: skip
            if decided:
                until = datetime.fromisoformat(max(decided)) + timedelta(days=self.cfg.cooldown_days)
                if self.now() < until:
                    return f"쿨다운 중({until.astimezone(KST):%m-%d %H:%M} 까지)"
        return None

    def due(self, snap: CoreSnapshot, targets: dict[str, float]) -> tuple[str, str] | None:
        cfg = self.cfg
        runs = self.runs()
        done = [r for r in runs if r["approved_at"]]
        if done and cfg.cashflow_min_krw > 0:
            change = cfg.capital_krw - done[-1]["capital"]
            if abs(change) >= cfg.cashflow_min_krw:
                return "CASHFLOW", f"코어 원금 {change:+,.0f}원"
        if cfg.time != "none":
            handled = {
                _period_key(datetime.fromisoformat(r["created_at"]).astimezone(KST).date(), cfg.time)
                for r in runs
                if r["status"] != "expired"
            }
            if _period_key(self.today(), cfg.time) not in handled:
                return "TIME", f"{cfg.time} 주기"
        drift = max_drift(snap, targets)
        if cfg.drift_pct > 0 and drift >= cfg.drift_pct:
            return "DRIFT", f"최대 이탈 {drift:.2f}%p ≥ {cfg.drift_pct:g}%p"
        return None

    def check(self) -> dict:
        """TIME·DRIFT·CASHFLOW 점검 → 제안(auto_execute 면 바로 실행). run-day 가 하루 한 번 부른다."""
        if why := self.blocked_reason("DRIFT"):
            return {"run_id": None, "reason": why}
        targets = self.targets()
        snap = self.snapshot()
        hit = self.due(snap, targets)
        if hit is None:
            return {"run_id": None, "reason": f"트리거 없음(최대 이탈 {max_drift(snap, targets):.2f}%p)"}
        result = self._propose(hit[0], hit[1], snap, targets)
        if result["run_id"] and self.cfg.auto_execute:
            result["status"] = self.approve(result["run_id"], note="자동 실행")["status"]
        return result

    def propose(self) -> dict:
        """사용자가 직접 요청한 제안(MANUAL). 쿨다운은 보지 않는다."""
        if why := self.blocked_reason("MANUAL"):
            return {"run_id": None, "reason": why}
        targets = self.targets()
        return self._propose("MANUAL", "사용자 요청", self.snapshot(), targets)

    def _propose(self, trigger: str, note: str, snap: CoreSnapshot, targets: dict[str, float]) -> dict:
        plan, skipped = plan_orders(snap, targets, self.cfg, self.costs, self.today(), blocked=self._busy_symbols())
        if not plan:
            return {"run_id": None, "trigger": trigger, "reason": "주문할 것 없음(밴드 안)", "skipped": skipped}
        drift = max_drift(snap, targets)
        goal = dict(targets) | {s: 0.0 for s in snap.held if s not in targets}
        goal["CASH"] = round(100 - sum(targets.values()), 4)
        ts = O.now_iso(self.now())
        with self.store.conn:
            cur = self.store.conn.execute(
                "INSERT INTO rebalance_runs (user_id, environment, trigger, status, method, capital, nav, max_drift_pct,"
                " before, target, plan, note, created_at, updated_at) VALUES (?, ?, ?, 'proposed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.store.user_id, self.env, trigger, self.cfg.method, float(self.cfg.capital_krw),
                    round(snap.nav, 2), round(drift, 4), json.dumps(snap.weights(targets)), json.dumps(goal),
                    json.dumps(plan, ensure_ascii=False), note[:300], ts, ts,
                ),
            )  # fmt: skip
        rid = cur.lastrowid
        n_sell = sum(o["side"] == "sell" for o in plan)
        self.orders.notifier.notice(
            "rebalance_proposed",
            f"리밸런스 제안 #{rid} ({trigger}: {note}) 매도 {n_sell}건·매수 {len(plan) - n_sell}건 — "
            f"승인: qts rebalance approve {rid}",
        )
        return {"run_id": rid, "trigger": trigger, "status": "proposed", "orders": plan, "skipped": skipped}

    # ── 승인·실행 ───────────────────────────────────────────────────────
    def _halted(self) -> str | None:
        self.store.refresh_risk()
        if self.store.risk.get("kill_switch") or self.store.risk.get("auto_enabled") is False:
            return f"비상정지: {self.store.risk.get('halt_reason') or ''}"
        return None

    def _cannot_trade(self) -> str | None:
        if why := self._halted():
            return why
        session, why = market_state(self.now(), self.cal)
        if session != "open" and (self.cycle.settings.kis_enforce_market_hours or self.env != "mock"):
            return why
        return None

    def reject(self, run_id: int) -> dict:
        if not self._move(run_id, "proposed", "rejected", finished_at=O.now_iso(self.now())):
            raise RebalanceError(f"#{run_id} 는 제안 상태가 아닙니다({self.get(run_id)['status']})")
        return self.get(run_id)

    def approve(self, run_id: int, note: str = "사용자 승인") -> dict:
        """제안을 실행한다. 현재가·열린 주문으로 다시 계산하되, 제안에서 본 수량보다 많이 내지 않는다."""
        valid = self.pending()
        if valid is None or valid["id"] != int(run_id):
            raise RebalanceError(f"#{run_id} 는 승인할 수 있는 제안이 아닙니다({self.get(run_id)['status']})")
        if r := self.active():
            raise RebalanceError(f"리밸런스 #{r['id']} 가 진행 중입니다")
        if why := self._cannot_trade():
            raise RebalanceError(f"지금은 실행할 수 없습니다 — {why}")
        account = self.orders.account()  # 잔고를 못 읽으면 제안 상태 그대로 둔다
        snap = self.snapshot(account, valid["target"].keys() - {"CASH"})
        text = f"{valid['note']} · {note}"[:300]
        if not self._move(run_id, "proposed", "placing_sells", approved_at=O.now_iso(self.now()), note=text):
            raise RebalanceError(f"#{run_id} 를 다른 프로세스가 먼저 처리했습니다")
        try:
            self._place(self.get(run_id), "sell", account, snap)
        finally:
            self._move(run_id, "placing_sells", "selling")
        self.advance()
        return self.get(run_id)

    def advance(self) -> dict | None:
        """진행 중인 리밸런스를 한 단계 민다. 체결 확인(orders.confirm) 뒤에 부른다. 여러 번 불러도 안전하다."""
        run = self.active()
        if run is None:
            return None
        rid = run["id"]
        if run["status"] in PLACING:
            if self.now() - datetime.fromisoformat(run["updated_at"]) < STALE_PLACING:
                return run  # 다른 프로세스가 주문을 내는 중
            self._move(rid, run["status"], "selling" if run["status"] == "placing_sells" else "buying")
            run = self.get(rid)
        mine = self.run_orders(rid)
        if any(o.status in O.OPEN for o in mine):
            return run
        if run["status"] == "selling":
            stop = None
            if any(o.status == O.LOST for o in mine):
                stop = "결과를 모르는 매도 주문(LOST)이 있어 매수하지 않음"
            elif O.kst_date(run["approved_at"]) != self.today().isoformat():
                stop = "날이 바뀌어 매수하지 않음"
            elif why := self._cannot_trade():
                stop = f"매수하지 않음 — {why}"
            if stop:
                return self._finish(run, stop)
            try:
                account = self.orders.account()
                snap = self.snapshot(account, run["target"].keys() - {"CASH"})
            except Exception as exc:  # noqa: BLE001 - 잔고·시세를 못 읽으면 다음 회차에 다시
                logger.warning("리밸런스 #%s 매수 보류: %s", rid, exc)
                return run
            if not self._move(rid, "selling", "placing_buys"):
                return self.get(rid)
            try:
                self._place(run, "buy", account, snap)
            finally:
                self._move(rid, "placing_buys", "buying")
            run = self.get(rid)
            if any(o.status in O.OPEN for o in self.run_orders(rid)):
                return run
        return self._finish(run)

    def _place(self, run: dict, side: str, account, snap: CoreSnapshot) -> None:
        targets = {s: w for s, w in run["target"].items() if s != "CASH"}
        approved = {o["symbol"]: o["qty"] for o in run["plan"] if o["side"] == side}
        plan, _ = plan_orders(snap, targets, self.cfg, self.costs, self.today(), blocked=self._busy_symbols())
        orders = [
            C.PlannedOrder(
                o["symbol"], o["name"], side, min(o["qty"], approved[o["symbol"]]), o["price"],
                [f"리밸런스 #{run['id']} 목표 {targets.get(o['symbol'], 0):.2f}%"],
            )
            for o in plan
            if o["side"] == side and o["symbol"] in approved
        ]  # fmt: skip
        if not orders:
            return
        cyc = self.cycle
        ctx = C.CycleContext(
            cyc.settings, self.store, cyc.market, cyc.broker, orders=self.orders, calendar=self.cal,
            order_cfg=cyc.order_cfg, clock=self.clock, origin=REBALANCE, core=self.cfg,
        )  # fmt: skip
        state = C.LoadedState(
            cycle_id=f"rebalance#{run['id']}",
            started_at=self.now(),
            limits=risk_guard.RiskLimits.from_settings(cyc.settings, self.store),
            halted=False,
            halt_reason=None,
            positions={},
            stop_blocked={},
            account=account,
        )
        gate = C.risk_gate(ctx, state, C.MarketSnapshot({}, {}, {}, []), C.OrderPlan(orders))
        if gate.halted:
            C._halt(ctx, gate.halt_reason or "일손실 한도", gate.risk.get("day_pnl_pct"))
            return
        C.submit(ctx, state, gate)
        for sk in gate.skipped:
            logger.warning("리밸런스 #%s 주문 생략 %s %s: %s", run["id"], sk["side"], sk["symbol"], sk["detail"])
            self.store.log_event("rebalance_skip", {"id": run["id"], **C._public_skip(sk)})

    def _finish(self, run: dict, note: str = "") -> dict:
        """주문이 모두 끝난 뒤 체결 수량으로 after 비중을 기록한다(R5). 잔고를 못 읽으면 다음 회차에 다시."""
        mine = self.run_orders(run["id"])
        try:
            after = self.snapshot(extra_symbols=run["target"].keys() - {"CASH"}).weights(
                run["target"].keys() - {"CASH"}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("리밸런스 #%s 마감 보류: %s", run["id"], exc)
            return run
        if not any(o.filled_qty for o in mine):
            status = "failed"
        elif len(mine) >= len(run["plan"]) and all(o.status == O.FILLED for o in mine):
            status = "done"
        else:
            status = "incomplete"
        text = " · ".join(x for x in (run["note"], note) if x)[:300]
        if self._move(
            run["id"], run["status"], status, after=json.dumps(after), finished_at=O.now_iso(self.now()), note=text
        ):
            filled = sum(o.status == O.FILLED for o in mine)
            self.orders.notifier.notice(
                "rebalance_finished",
                f"리밸런스 #{run['id']} {status}: 전량 체결 {filled}/{len(mine)}건" + (f" — {note}" if note else ""),
            )
        return self.get(run["id"])


__all__ = ["ACTIVE", "CoreSnapshot", "RebalanceError", "Rebalancer", "max_drift", "plan_orders"]
