# 출처: lumina-invest app/services/auto_trade.py @ 3459717 —
#   _place_live_order_via_gateway(PENDING 선커밋 → 전송 → 결과 기록), confirm_live_fills(오래된 순 순환·소프트 데드라인·
#   당일 목록 회차당 1회·슬리피지·N분 미체결 취소), cancel_open_live_orders, open_live_order_exposure,
#   _kis_sell_quantity(보유 − 미확정 매도), 봇 소유 범위(_run_quant_cycle 910~928행)
# 변경: 게이트웨이(stock-coin-trade) 대신 KIS 직접 호출(D7) → 멱등 재전송 없음. UNKNOWN 은 당일 목록 대조(종목·방향·
#   수량·시각) + 후보 2건 이상이면 매칭 안 함·알림(원본은 candidates[-1] 을 골라 잘못 매칭할 수 있음), 10분 → LOST.
#   상태 전이는 OrderBook.transition 으로만(원본은 브로커가 준 문자열을 검사 없이 저장). 봇 소유 범위를 "접수된 BUY"
#   에서 "체결된 BUY 수량 − 체결된 SELL 수량"으로 좁힘(원본은 주문번호만 있어도 소유로 봄 → 사용자 보유분 매도 가능).
#   KIS 모의 체결 추정(holdings_inference, 계약서 v0.4)을 클라이언트 쪽에서 구현. 슬리피지 부호를 "+ = 불리"로 통일.
"""주문·체결 계층 (PRD §4.7 F-O1~F-O8, F-R3).

OrderManager 한 개가 한 브로커 환경(mock / paper / real)의 주문을 맡는다.
  submit()        PENDING 커밋 → 전송 → ACCEPTED / UNKNOWN / REJECTED
  confirm()       열린 주문 확인(F-O5): 당일 목록 1회 조회, 주문번호 대조 → 없으면 보유수량 추정(F-O6),
                  주문번호 없는 UNKNOWN 은 종목·방향·수량·시각 대조(F-O3), 10분 → LOST, 30분 미체결 → 취소 요청
  cancel_all()    비상정지용 미체결 전량 취소 요청(실패해도 계속, F-C4)
  bot_positions() 봇 소유 범위(F-O8) = 봇 체결 BUY − 체결 SELL ∩ 실제 보유
  sellable()      매도 수량 = min(요청, 매도가능 − 미확정 매도(LOST 포함))
  reconcile()     장부(봇 체결 기록) ↔ 잔고 대조 — "장부=잔고 불일치 0" 지표
"""

from __future__ import annotations

import logging
import time as _time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from ..broker import orders as O
from ..broker.base import BalanceError, BrokerError, OrderRejected, OrderUncertain, code6, validate_balance
from ..broker.kis import same_order_no
from ..broker.real_guard import LiveOrderBlocked
from ..broker.settings import OrderConfig
from ..data.universe import QUANT_STOCKS, STOCK_MAP
from ..report.notify import Notifier

logger = logging.getLogger(__name__)

SYMBOL_OF_CODE = {code6(s["symbol"]): s["symbol"] for s in QUANT_STOCKS}


# 봇이 낸 주문의 출처: 전략 매매 / 리밸런싱 코어(M7-A). 둘 다 봇 소유지만 서로의 몫은 팔지 않는다.
STRATEGY, REBALANCE = "auto", "rebalance"
BOT_ORIGINS = (STRATEGY, REBALANCE)


def slot_symbol(symbol: str, origin: str) -> str:
    """쿨다운 슬롯 이름. 코어 주문이 전략의 손절 슬롯을 막거나 풀지 않게 나눈다."""
    return symbol if origin == STRATEGY else f"{origin}:{symbol}"


def symbol_of(code: str) -> str:
    return SYMBOL_OF_CODE.get(code, code)


@dataclass
class Account:
    """검증된 잔고(F-O7). holdings 키 = 6자리 코드."""

    cash: float
    total_eval: float
    holdings: dict[str, dict]
    environment: str
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def holdings_value(self) -> float:
        return float(self.total_eval) - float(self.cash)

    def qty(self, symbol: str) -> int:
        return int((self.holdings.get(code6(symbol)) or {}).get("quantity", 0))

    def value_of(self, symbol: str) -> float:
        h = self.holdings.get(code6(symbol)) or {}
        return float(h.get("eval_amount") or int(h.get("quantity", 0)) * float(h.get("current_price") or 0))


def slippage_pct(side: str, ref_price: float | None, avg_fill: float | None) -> float | None:
    """+ = 불리(매수는 비싸게, 매도는 싸게 체결)."""
    if not ref_price or not avg_fill:
        return None
    raw = (float(avg_fill) / float(ref_price) - 1) * 100
    return round(raw if side == "buy" else -raw, 4)


class OrderManager:
    def __init__(
        self,
        store,
        broker,
        cfg: OrderConfig | None = None,
        *,
        notifier: Notifier | None = None,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = _time.monotonic,
        live_guard=None,
    ):
        self.store = store
        self.broker = broker
        self.cfg = cfg or OrderConfig.load()
        self.env = str(getattr(broker, "environment", "mock"))
        self.book = O.OrderBook(store, self.env)
        self.notifier = notifier or Notifier(store)
        self.clock = clock or (lambda: datetime.now(UTC))
        self.monotonic = monotonic
        self.live_guard = live_guard  # environment=real 주문의 문지기(qts/live/guard.py). 없으면 실전 주문 금지

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    def today(self) -> str:
        return O.kst_date(self.now())

    # ── 잔고 ────────────────────────────────────────────────────────────
    def account(self) -> Account:
        raw = self.broker.balance()
        holdings = validate_balance(raw)
        return Account(float(raw["cash"]), float(raw["total_eval"]), holdings, self.env, raw)

    # ── 봇 소유 범위·예약 (F-O8, F-R3) ─────────────────────────────────
    def bot_quantities(self, origin: str | None = None) -> dict[str, int]:
        """봇이 이 환경에서 체결한 BUY − SELL 수량(종목별). 체결 확인된 수량만(F-O7). origin 을 주면 그 몫만."""
        qty: dict[str, int] = {}
        for o in self.book.list():
            if o.origin not in (BOT_ORIGINS if origin is None else (origin,)) or o.filled_qty <= 0:
                continue
            qty[o.symbol] = qty.get(o.symbol, 0) + (o.filled_qty if o.side == "buy" else -o.filled_qty)
        return {s: q for s, q in qty.items() if q != 0}

    def bot_positions(self, account: Account, origin: str = STRATEGY) -> dict[str, dict]:
        """그 출처 몫의 보유 = 봇 체결 수량 ∩ 실제 보유(작은 쪽). 사용자가 직접 산 종목·수량은 넣지 않는다.

        전략과 코어가 같은 종목을 가졌는데 실제 보유가 모자라면 전략 몫을 먼저 채운다.
        """
        out: dict[str, dict] = {}
        strategy = self.bot_quantities(STRATEGY) if origin != STRATEGY else {}
        for symbol, q in self.bot_quantities(origin).items():
            held = account.qty(symbol) - max(0, strategy.get(symbol, 0))
            n = min(q, held)
            if n <= 0:
                continue
            h = account.holdings.get(code6(symbol)) or {}
            out[symbol] = {
                "name": h.get("name") or (STOCK_MAP.get(symbol) or {}).get("name", symbol),
                "quantity": int(n),
                "avg_price": float(h.get("avg_price") or 0),
                "current_price": float(h.get("current_price") or 0),
                "bot_qty": int(q),
                "broker_qty": account.qty(symbol),
            }
        return out

    def _is_today(self, o: O.Order) -> bool:
        return o.day == self.today()

    def open_buy_exposure(self, origin: str | None = None) -> dict[str, float]:
        """미체결 매수 금액(잔여 × 지정가) — 비중·현금 계산에 미리 포함(F-R3). 오늘 LOST 도 넣는다(체결됐을 수 있음)."""
        out: dict[str, float] = {}
        for o in self.book.list((*O.OPEN, O.LOST), side="buy"):
            if (o.status == O.LOST and not self._is_today(o)) or (origin and o.origin != origin):
                continue
            px = float(o.limit_price or o.ref_price or 0)
            if o.remaining and px:
                out[o.symbol] = out.get(o.symbol, 0.0) + o.remaining * px
        return out

    def sell_reserved(self, symbol: str, origin: str | None = None) -> int:
        """미확정 매도 예약 수량(열린 매도 + 오늘 LOST 매도의 잔여)."""
        total = 0
        for o in self.book.list(O.SELL_RESERVING, side="sell", symbol=symbol):
            if (o.status == O.LOST and not self._is_today(o)) or (origin and o.origin != origin):
                continue
            total += o.remaining
        return total

    def ordered_today(self, symbol: str, side: str, origin: str = STRATEGY) -> O.Order | None:
        """오늘 같은 종목·방향으로 살아 있거나(열림·LOST) 체결된 주문. 일봉 전략은 하루 한 번만 낸다(F-C2).

        체결이 끝난 다른 출처의 주문은 막지 않는다(코어가 판 날에도 전략 손절은 나가야 한다).
        """
        for o in self.book.list(side=side, symbol=symbol):
            if self._is_today(o) and (o.status in (*O.OPEN, O.LOST) or (o.filled_qty > 0 and o.origin == origin)):
                return o
        return None

    def sellable(self, symbol: str, requested: int, account: Account, origin: str = STRATEGY) -> tuple[int, str | None]:
        h = account.holdings.get(code6(symbol)) or {}
        held = int(h.get("quantity", 0))
        if held <= 0:
            return 0, "실제 보유수량 없음 — 매도 생략"
        bot = int((self.bot_positions(account, origin).get(symbol) or {}).get("quantity", 0))
        reserved = self.sell_reserved(symbol)
        free = min(held, int(h.get("sellable_qty", held))) - reserved
        avail = max(0, min(free, bot - self.sell_reserved(symbol, origin)))
        qty = min(int(requested), avail)
        note = f"보유 {held}주 / 봇 소유 {bot}주 / 미확정 매도 {reserved}주 / 허용 {qty}주"
        return qty, (note if qty < requested else None)

    # ── 제출 (F-O2, F-O3) ───────────────────────────────────────────────
    def submit(
        self,
        *,
        symbol: str,
        name: str,
        side: str,
        qty: int,
        limit_price: int,
        ref_price: float | None,
        signal_price: float | None,
        holdings_before: int | None,
        cycle_id: str | None,
        reason: str = "",
        avg_before: float | None = None,
        origin: str = STRATEGY,
    ) -> O.Order:
        if self.env == "real":  # F-O9: 제출 전 거부 + 기록. 문지기가 없으면 막는다
            blocked = (
                ("live_guard_missing", "실전 안전 점검(LiveGuard)이 연결되지 않음")
                if self.live_guard is None
                else self.live_guard.check_order(
                    self.book, symbol=symbol, side=side, amount=int(qty) * float(limit_price), day=self.today()
                )
            )
            if blocked:
                code, detail = blocked
                self.notifier.alert("live_order_blocked", f"실전 주문 거부 {side} {symbol} x{qty}: {detail}", code=code)
                raise LiveOrderBlocked(code, detail)
        order = self.book.create_pending(
            symbol=symbol,
            name=name,
            side=side,
            qty=qty,
            limit_price=limit_price,
            ref_price=ref_price,
            signal_price=signal_price,
            holdings_before=holdings_before,
            cycle_id=cycle_id,
            reason=reason,
            origin=origin,
            now=self.now(),
            extra={"avg_before": avg_before} if avg_before else None,
        )
        sent_at = O.now_iso(self.now())
        try:
            res = self.broker.place_order(symbol, side, int(qty), float(limit_price), order_type="LIMIT")
        except OrderRejected as exc:
            order = self.book.transition(
                order,
                O.REJECTED,
                now=self.now(),
                reject_code=exc.code or exc.rt_cd or "REJECTED",
                message=str(exc),
                submitted_at=sent_at,
            )
            self.notifier.alert(
                "order_rejected", f"주문 거부 {side} {symbol} x{qty}: {exc}", coid=order.client_order_id
            )
            return order
        except (OrderUncertain, BrokerError, Exception) as exc:  # 결과를 모르면 UNKNOWN — 접수됐을 수 있다
            kind = "OrderUncertain" if isinstance(exc, OrderUncertain) else type(exc).__name__
            order = self.book.transition(
                order, O.UNKNOWN, now=self.now(), message=f"전송 결과 미확인({kind}): {exc}", submitted_at=sent_at
            )
            self.notifier.alert(
                "order_unknown", f"주문 결과 미확인 {side} {symbol} x{qty}: {exc}", coid=order.client_order_id
            )
            return order
        return self.book.transition(
            order,
            O.ACCEPTED,
            now=self.now(),
            kis_order_no=str(res.get("order_no") or ""),
            org_no=str(res.get("org_no") or "") or None,
            broker_time=str(res.get("order_time") or "") or None,
            message=str(res.get("message") or "접수"),
            submitted_at=sent_at,
        )

    # ── 체결 확인 (F-O5, F-O3, F-O6) ───────────────────────────────────
    def confirm(self, deadline_sec: float | None = None) -> dict:
        budget = self.cfg.soft_deadline_sec if deadline_sec is None else deadline_sec
        stop_at = self.monotonic() + max(0.0, budget)
        summary = {
            "checked": 0,
            "updated": 0,
            "filled": 0,
            "recovered": 0,
            "lost": 0,
            "ambiguous": 0,
            "inferred": 0,
            "cancel_requested": 0,
            "expired": 0,
            "errors": [],
            "deferred": 0,
            "slippage_pct": [],
        }
        rows = self.book.open_orders()
        rows += [o for o in self.book.list((O.LOST,)) if self._is_today(o)]  # 늦게 나타난 LOST 도 다시 본다
        rows = rows[: self.cfg.batch_limit]
        lists: dict[str, list[dict] | None] = {}
        acct: dict[str, Account | None] = {}

        def day_list(day: str) -> list[dict] | None:
            if day not in lists:
                try:
                    lists[day] = self.broker.today_orders(day.replace("-", ""))
                except Exception as exc:
                    summary["errors"].append(f"주문 목록 조회 실패({day}): {exc}")
                    lists[day] = None
            return lists[day]

        def account() -> Account | None:
            if "a" not in acct:
                try:
                    acct["a"] = self.account()
                except (BalanceError, BrokerError, Exception) as exc:
                    summary["errors"].append(f"잔고 조회 실패: {exc}")
                    acct["a"] = None
            return acct["a"]

        for idx, order in enumerate(rows):
            if self.monotonic() > stop_at:
                summary["deferred"] = len(rows) - idx
                logger.warning("체결 확인 예산 초과 — %d건을 다음 회차로", summary["deferred"])
                break
            summary["checked"] += 1
            try:
                self._confirm_one(order, day_list, account, summary)
            except O.InvalidTransition as exc:
                summary["errors"].append(f"{order.client_order_id}: {exc}")
                logger.error("상태 전이 오류 %s: %s", order.client_order_id, exc)
            finally:
                try:
                    self.book.touch(self.book.get(order.id), now=self.now(), last_checked_at=O.now_iso(self.now()))
                except Exception:  # noqa: BLE001 - 확인 시각 기록 실패는 다음 회차에 다시 본다
                    pass
        return summary

    def _confirm_one(self, order: O.Order, day_list, account, summary: dict) -> None:
        now = self.now()
        before_status, before_filled = order.status, order.filled_qty
        # PENDING 이 오래 남아 있으면 전송 중 중단(프로세스 종료 등) — UNKNOWN 으로 보고 대조한다.
        if order.status == O.PENDING:
            if (now - datetime.fromisoformat(order.created_at)).total_seconds() < self.cfg.pending_grace_sec:
                return
            order = self.book.transition(order, O.UNKNOWN, now=now, message="PENDING 상태로 남음 — 전송 결과 미확인")
        rows = day_list(order.day)
        if rows is None:
            return
        row = None
        if order.kis_order_no:
            row = next((r for r in rows if same_order_no(r.get("order_no"), order.kis_order_no)), None)
        else:
            row = self._match(order, rows, summary)
            if row is not None:
                order = self.book.touch(
                    order,
                    now=now,
                    kis_order_no=str(row["order_no"]),
                    org_no=str(row.get("org_no") or "") or None,
                    broker_time=str(row.get("order_time") or "") or None,
                    lookup="matched_daily_list",
                    message="응답 미수신 주문을 당일 주문 목록에서 대조해 복구",
                )
                summary["recovered"] += 1
        if row is not None:
            cancels = [
                r for r in rows if same_order_no(r.get("orig_order_no"), order.kis_order_no) and r.get("cancelled")
            ]
            order = self._apply_row(order, row, cancels)
        else:
            order = self._infer_or_age(order, account, summary)
        # 전날 주문이 아직 열려 있으면 소멸(KRX 당일 주문)
        if order.status in O.OPEN and order.day != self.today():
            order = self._expire(order, summary)
        # N분 미체결 → 취소 요청
        if order.status in O.CANCELLABLE and order.kis_order_no and self.cfg.cancel_open_after_min > 0:
            if order.age_min(now) >= self.cfg.cancel_open_after_min:
                order = self.cancel(order, f"{self.cfg.cancel_open_after_min:g}분 미체결 자동 취소")
                if order.status == O.CANCEL_REQUESTED:
                    summary["cancel_requested"] += 1
        if order.status != before_status or order.filled_qty != before_filled:
            summary["updated"] += 1
            if order.status == O.FILLED:
                summary["filled"] += 1
                if order.slippage_pct is not None:
                    summary["slippage_pct"].append(order.slippage_pct)
            if order.filled_qty > before_filled:
                px = "" if not order.avg_fill_price else f" @{order.avg_fill_price:,.0f}"
                est = " (보유수량 변화로 추정)" if order.fill_source == "inferred" else ""
                self.notifier.notice(
                    "fill",
                    f"체결 {order.side} {order.name} {order.symbol} {order.filled_qty}/{order.qty}주{px}{est}",
                    coid=order.client_order_id,
                )
            if order.status == O.LOST:
                summary["lost"] += 1
            if order.fill_source == "inferred" and order.filled_qty != before_filled:
                summary["inferred"] += 1
        self._release_slot_if_dead(order, before_status)

    def _match(self, order: O.Order, rows: list[dict], summary: dict) -> dict | None:
        """주문번호 없는 주문을 당일 목록에서 종목·방향·수량·시각으로 대조. 후보가 정확히 1건일 때만(F-O3)."""
        claimed = self.book.claimed_order_nos()
        created = datetime.fromisoformat(order.created_at).astimezone(O.KST)
        lo = created - timedelta(seconds=self.cfg.match_window_before_sec)
        hi = created + timedelta(minutes=self.cfg.match_window_after_min)
        code = code6(order.symbol)
        cands = []
        for r in rows:
            if r.get("symbol") != code or r.get("side") != order.side or int(r.get("qty") or 0) != order.qty:
                continue
            if r.get("orig_order_no"):  # 취소·정정 주문 행
                continue
            if any(same_order_no(r.get("order_no"), c) for c in claimed):
                continue
            t = str(r.get("order_time") or "")
            if len(t) >= 6:
                at = created.replace(hour=int(t[:2]), minute=int(t[2:4]), second=int(t[4:6]), microsecond=0)
                if not lo <= at <= hi:
                    continue
            cands.append(r)
        if len(cands) == 1:
            return cands[0]
        if len(cands) >= 2:
            summary["ambiguous"] += 1
            if not order.extra.get("ambiguous_alerted"):
                self.notifier.alert(
                    "order_ambiguous",
                    f"응답 미수신 주문 {order.side} {order.symbol} x{order.qty} — 같은 조건 주문 {len(cands)}건, 자동 매칭 안 함",
                    coid=order.client_order_id,
                    candidates=[c.get("order_no") for c in cands],
                )
            self.book.touch(order, now=self.now(), lookup="ambiguous_daily_list", extra={"ambiguous_alerted": True})
        return None

    def _apply_row(self, order: O.Order, row: dict, cancels: list[dict]) -> O.Order:
        filled = min(order.qty, max(order.filled_qty, int(row.get("filled_qty") or 0)))
        avg = float(row.get("avg_price") or 0) or order.avg_fill_price
        cancelled = bool(row.get("cancelled")) or any(int(c.get("qty") or 0) > 0 for c in cancels)
        if not cancelled and int(row.get("remaining_qty", order.qty - filled)) == 0 and filled < order.qty:
            cancelled = True  # 잔여 0 인데 전량 체결이 아님 = 취소·소멸
        if row.get("rejected") and filled == 0:
            target = O.REJECTED
        elif filled >= order.qty:
            target = O.FILLED
        elif cancelled:
            target = O.CANCELLED
        elif filled > 0:
            target = O.PARTIALLY_FILLED
        else:
            target = O.ACCEPTED
        return self._move(order, target, filled, avg, source="broker", lookup="daily_list")

    def _move(
        self, order: O.Order, target: str, filled: int, avg: float | None, *, source: str, lookup: str
    ) -> O.Order:
        """목표 상태로 옮긴다. 허용되지 않는 방향(취소 대기 중 부분 체결 등)이면 상태는 두고 체결 수량만 갱신."""
        now = self.now()
        fields: dict = {"lookup": lookup}
        qty_changed = filled != order.filled_qty
        if qty_changed:
            fields.update(filled_qty=filled, avg_fill_price=avg, fill_source=source)
        if target == O.FILLED:
            slip = slippage_pct(order.side, order.ref_price, avg)
            fields["slippage_pct"] = slip
            if order.signal_price and avg:
                fields["extra"] = {"gap_vs_signal_pct": slippage_pct(order.side, order.signal_price, avg)}
            fields["message"] = f"체결 완료({source}) {filled}주" + (
                f" @{avg:,.0f} · 슬리피지 {slip:+.3f}%" if avg and slip is not None else ""
            )
        elif target == O.CANCELLED:
            fields["message"] = f"취소 확인(체결 {filled}/{order.qty})"
        if target != order.status and O.can_transition(order.status, target):
            return self.book.transition(order, target, now=now, **fields)
        if qty_changed and O.can_transition(order.status, order.status):
            for k in ("slippage_pct", "extra", "message"):
                fields.pop(k, None)
            return self.book.transition(order, order.status, now=now, **fields)
        if qty_changed:
            logger.error(
                "체결 수량 변화를 반영할 수 없는 상태 %s → %s (%s)", order.status, target, order.client_order_id
            )
        return self.book.touch(order, now=now, lookup=lookup)

    def _infer_or_age(self, order: O.Order, account, summary: dict) -> O.Order:
        """목록에 없을 때: 보유수량 변화로 체결 추정(F-O6) → 그래도 모르면 UNKNOWN 은 10분 뒤 LOST."""
        now = self.now()
        inferred = self._infer(order, account)
        if inferred is not None:
            filled, avg = inferred
            target = O.FILLED if filled >= order.qty else O.PARTIALLY_FILLED
            moved = self._move(order, target, filled, avg, source="inferred", lookup="holdings_inference")
            if not order.kis_order_no and moved.status != order.status:
                summary["recovered"] += 1
            return moved
        if order.status == O.UNKNOWN and not order.kis_order_no:
            age = order.age_min(now)
            if age > self.cfg.unknown_lost_min:
                lost = self.book.transition(
                    order,
                    O.LOST,
                    now=now,
                    lookup="not_found",
                    message=f"응답 미수신 {age:.0f}분 — 당일 목록·보유수량에서 찾지 못함. 증권사 기록에서 수동 확인 필요",
                )
                self.notifier.alert(
                    "order_lost",
                    f"주문 LOST {order.side} {order.symbol} x{order.qty} ({order.client_order_id}) — 수동 확인 필요",
                    coid=order.client_order_id,
                )
                return lost
        return order

    def _infer(self, order: O.Order, account) -> tuple[int, float | None] | None:
        if order.holdings_before is None:
            return None
        # 같은 종목에 다른 열린 주문이 있으면 어느 주문이 체결됐는지 나눌 수 없다(계약서 ambiguous_open_orders).
        others = [
            o for o in self.book.list((*O.OPEN, O.LOST), symbol=order.symbol) if o.id != order.id and self._is_today(o)
        ]
        if others:
            self.book.touch(order, now=self.now(), lookup="ambiguous_open_orders")
            return None
        acct = account()
        if acct is None:
            return None
        now_q = acct.qty(order.symbol)
        before = int(order.holdings_before)
        delta = now_q - before if order.side == "buy" else before - now_q
        filled = max(0, min(order.qty, delta))
        if filled <= order.filled_qty:
            return None
        avg: float | None = None
        h = acct.holdings.get(code6(order.symbol)) or {}
        avg_before = order.extra.get("avg_before")
        if order.side == "buy" and h.get("avg_price") and now_q > 0 and avg_before is not None:
            est = (float(h["avg_price"]) * now_q - float(avg_before) * before) / max(1, now_q - before)
            avg = round(est, 2) if est > 0 else None
        if avg is None:
            avg = float(order.limit_price or order.ref_price or 0) or None  # 추정 불가 → 지정가(보수적)
        return filled, avg

    def _expire(self, order: O.Order, summary: dict) -> O.Order:
        now = self.now()
        summary["expired"] += 1
        if order.status in (O.ACCEPTED, O.PARTIALLY_FILLED, O.CANCEL_REQUESTED):
            return self.book.transition(
                order,
                O.CANCELLED,
                now=now,
                message=f"전일 미체결 소멸(당일 주문) — 체결 {order.filled_qty}/{order.qty}",
            )
        if order.status == O.UNKNOWN:
            lost = self.book.transition(order, O.LOST, now=now, message="전일 결과 미확인 주문 — 수동 확인 필요")
            self.notifier.alert(
                "order_lost", f"전일 미확인 주문 LOST {order.client_order_id}", coid=order.client_order_id
            )
            return lost
        return order

    def _release_slot_if_dead(self, order: O.Order, before_status: str) -> None:
        """미체결로 끝난 주문(거부·체결 0 취소)은 쿨다운 슬롯 반환(F-R3)."""
        if order.status == before_status:
            return
        if order.status == O.REJECTED or (order.status == O.CANCELLED and order.filled_qty == 0):
            from ..risk import risk_guard

            try:
                risk_guard.release_order_slot(self.store, slot_symbol(order.symbol, order.origin), order.side)
            except Exception as exc:  # noqa: BLE001
                logger.error("쿨다운 슬롯 반환 실패 %s: %s", order.client_order_id, exc)

    # ── 취소 ────────────────────────────────────────────────────────────
    def cancel(self, order: O.Order, reason: str) -> O.Order:
        if order.status not in O.CANCELLABLE or not order.kis_order_no:
            return order
        try:
            self.broker.cancel_order(order.kis_order_no, order.org_no, order.remaining)
        except Exception as exc:
            logger.warning("취소 요청 실패 %s: %s", order.client_order_id, exc)
            return self.book.touch(order, now=self.now(), message=f"취소 요청 실패: {exc}")
        return self.book.transition(order, O.CANCEL_REQUESTED, now=self.now(), message=reason)

    def cancel_all(self, reason: str) -> dict:
        """미체결 전량 취소 요청(F-C4). 한 건 실패가 나머지를 막지 않는다. 주문번호 없는 주문은 당일 목록으로 먼저 대조."""
        summary = {"requested": 0, "failed": 0, "unresolved": 0, "orders": []}
        open_rows = self.book.list(O.OPEN)
        if any(not o.kis_order_no for o in open_rows):
            try:
                rows = self.broker.today_orders()
            except Exception as exc:  # noqa: BLE001
                rows = []
                summary["list_error"] = str(exc)
            dummy = {"ambiguous": 0}
            for o in open_rows:
                if o.kis_order_no or o.status not in (O.PENDING, O.UNKNOWN):
                    continue
                r = self._match(o, rows, dummy)
                if r is not None:
                    o = self.book.touch(o, now=self.now(), kis_order_no=str(r["order_no"]), org_no=r.get("org_no"))
                    self.book.transition(o, O.ACCEPTED, now=self.now(), message="비상정지 중 당일 목록 대조로 복구")
            open_rows = self.book.list(O.OPEN)
        for o in open_rows:
            if not o.kis_order_no or o.status not in O.CANCELLABLE:
                if o.status in (O.PENDING, O.UNKNOWN):
                    summary["unresolved"] += 1
                    summary["orders"].append({"coid": o.client_order_id, "result": "unresolved"})
                continue
            try:
                self.broker.cancel_order(o.kis_order_no, o.org_no, o.remaining)
            except Exception as exc:  # 취소 실패해도 정지는 계속(F-C4)
                summary["failed"] += 1
                summary["orders"].append({"coid": o.client_order_id, "result": "failed", "error": str(exc)[:200]})
                try:
                    self.book.touch(o, now=self.now(), message=f"비상정지 취소 실패: {exc}")
                except Exception:  # noqa: BLE001
                    pass
                continue
            summary["requested"] += 1
            summary["orders"].append({"coid": o.client_order_id, "result": "requested"})
            try:
                self.book.transition(o, O.CANCEL_REQUESTED, now=self.now(), message=f"비상정지 취소: {reason}"[:300])
            except Exception as exc:  # noqa: BLE001
                logger.error("취소 상태 기록 실패 %s: %s", o.client_order_id, exc)
        return summary

    # ── 장부 ↔ 잔고 대조 ───────────────────────────────────────────────
    def reconcile(self, account: Account) -> dict:
        """봇 체결 기록(장부)과 실제 잔고 대조.

        mismatch: 봇이 가졌다고 기록한 수량 > 실제 보유(장부가 잔고보다 많음 — 체결 누락·오기록 의심)
        outside : 실제 보유 > 봇 수량(사용자 직접 매매분 — 봇 범위 밖, 오류 아님)
        """
        bot = self.bot_quantities()
        mismatch, outside = [], []
        for symbol, q in sorted(bot.items()):
            held = account.qty(symbol)
            if q < 0 or held < q:
                mismatch.append({"symbol": symbol, "bot_qty": q, "broker_qty": held})
        for code, h in sorted(account.holdings.items()):
            sym = symbol_of(code)
            extra_q = int(h["quantity"]) - max(0, bot.get(sym, 0))
            if extra_q > 0:
                outside.append({"symbol": sym, "qty": extra_q})
        return {"mismatch": mismatch, "mismatch_count": len(mismatch), "outside_bot": outside}


__all__ = [
    "BOT_ORIGINS",
    "REBALANCE",
    "STRATEGY",
    "Account",
    "OrderManager",
    "slippage_pct",
    "slot_symbol",
    "symbol_of",
]
