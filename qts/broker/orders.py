# 출처: lumina-invest app/models/trading.py LIVE_ORDER_OPEN_STATUSES·docs/contracts/kis-autotrade-api.md 주문 상태 정규화
#       @ 3459717 (상태 이름만). 전이 표·client_order_id·저장 함수는 qts 에서 새로 작성(원본은 전이 검사가 없다).
"""주문 상태 기계와 orders 테이블 접근 (PRD F-O1·F-O2, §4.9).

    PENDING ─┬─▶ ACCEPTED ─┬─▶ PARTIALLY_FILLED ─▶ FILLED
             │             ├─▶ CANCEL_REQUESTED ─▶ CANCELLED
             │             └─▶ REJECTED / CANCELLED / FILLED
             ├─▶ REJECTED
             └─▶ UNKNOWN ──(재확인)──▶ ACCEPTED·PARTIALLY_FILLED·FILLED·REJECTED·CANCELLED | LOST

규칙
  - 주문은 브로커로 보내기 **전에** PENDING 행을 커밋한다(F-O2). 행이 없는 주문은 존재하지 않는다.
  - 표에 없는 전이는 `InvalidTransition`. 같은 상태로의 갱신은 PARTIALLY_FILLED(체결 수량 증가)·
    CANCEL_REQUESTED(취소 대기 중 일부 체결)·UNKNOWN(재확인 기록)만 허용한다.
  - FILLED·REJECTED·CANCELLED 는 끝 상태. LOST 는 자동 확인 대상에서 빠지지만, 사람이 증권사 기록으로
    대조해 바로잡을 수 있게(`origin=manual` 갱신) 끝 상태로 두지 않는다.
  - 체결 수량은 줄어들 수 없고 주문 수량을 넘을 수 없다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

KST = timezone(timedelta(hours=9))

PENDING = "PENDING"
ACCEPTED = "ACCEPTED"
PARTIALLY_FILLED = "PARTIALLY_FILLED"
FILLED = "FILLED"
REJECTED = "REJECTED"
CANCEL_REQUESTED = "CANCEL_REQUESTED"
CANCELLED = "CANCELLED"
UNKNOWN = "UNKNOWN"
LOST = "LOST"

STATUSES = (PENDING, ACCEPTED, PARTIALLY_FILLED, FILLED, REJECTED, CANCEL_REQUESTED, CANCELLED, UNKNOWN, LOST)
TERMINAL = frozenset({FILLED, REJECTED, CANCELLED})
# 체결 확인 루프가 도는 상태(브로커에 살아 있을 수 있는 주문)
OPEN = (PENDING, ACCEPTED, PARTIALLY_FILLED, CANCEL_REQUESTED, UNKNOWN)
# 취소 요청을 보낼 수 있는 상태(주문번호가 있어야 함)
CANCELLABLE = (ACCEPTED, PARTIALLY_FILLED)
# 매도 예약(미확정 매도)으로 보유수량에서 빼는 상태 — LOST 포함(PRD F-R3)
SELL_RESERVING = (*OPEN, LOST)

TRANSITIONS: dict[str, frozenset[str]] = {
    PENDING: frozenset({ACCEPTED, REJECTED, UNKNOWN}),
    UNKNOWN: frozenset({UNKNOWN, ACCEPTED, PARTIALLY_FILLED, FILLED, REJECTED, CANCELLED, LOST}),
    ACCEPTED: frozenset({PARTIALLY_FILLED, FILLED, CANCEL_REQUESTED, CANCELLED, REJECTED}),
    PARTIALLY_FILLED: frozenset({PARTIALLY_FILLED, FILLED, CANCEL_REQUESTED, CANCELLED}),
    CANCEL_REQUESTED: frozenset({CANCEL_REQUESTED, CANCELLED, FILLED}),
    LOST: frozenset({ACCEPTED, PARTIALLY_FILLED, FILLED, CANCELLED, REJECTED}),
    FILLED: frozenset(),
    REJECTED: frozenset(),
    CANCELLED: frozenset(),
}


class InvalidTransition(Exception):
    pass


def can_transition(src: str, dst: str) -> bool:
    if src not in TRANSITIONS or dst not in TRANSITIONS:
        return False
    return dst in TRANSITIONS[src]


def check_transition(src: str, dst: str) -> None:
    if src not in TRANSITIONS:
        raise InvalidTransition(f"알 수 없는 상태: {src}")
    if dst not in TRANSITIONS:
        raise InvalidTransition(f"알 수 없는 상태: {dst}")
    if dst not in TRANSITIONS[src]:
        raise InvalidTransition(f"허용되지 않는 전이: {src} → {dst}")


def status_for_fill(filled: int, qty: int) -> str:
    if filled <= 0:
        return ACCEPTED
    return FILLED if filled >= qty else PARTIALLY_FILLED


def kst_date(ts: str | datetime) -> str:
    d = datetime.fromisoformat(ts) if isinstance(ts, str) else ts
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.astimezone(KST).date().isoformat()


def make_client_order_id(user_id: str, symbol: str, side: str, day: str, seq: int) -> str:
    """F-O2: uid·종목·방향·날짜·순번 해시. 순번은 같은 날 같은 (uid, 종목, 방향) 의 몇 번째 주문인지."""
    raw = f"{user_id}|{symbol}|{side}|{day}|{int(seq)}"
    return "coid-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


@dataclass
class Order:
    id: int
    client_order_id: str
    environment: str
    symbol: str
    name: str
    side: str
    qty: int
    limit_price: float | None
    status: str
    filled_qty: int = 0
    avg_fill_price: float | None = None
    kis_order_no: str | None = None
    org_no: str | None = None
    ref_price: float | None = None
    signal_price: float | None = None
    slippage_pct: float | None = None
    fill_source: str | None = None
    origin: str = "auto"
    message: str = ""
    reject_code: str | None = None
    holdings_before: int | None = None
    cycle_id: str | None = None
    created_at: str = ""
    updated_at: str = ""
    submitted_at: str | None = None
    broker_time: str | None = None
    last_checked_at: str | None = None
    lookup: str | None = None
    reason: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def remaining(self) -> int:
        return max(0, int(self.qty) - int(self.filled_qty))

    @property
    def day(self) -> str:
        return kst_date(self.created_at)

    def age_min(self, now: datetime) -> float:
        created = datetime.fromisoformat(self.created_at)
        return (now - created).total_seconds() / 60

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["remaining"] = self.remaining
        return d


_COLUMNS = (
    "id, client_order_id, environment, symbol, name, side, qty, limit_price, status, filled_qty, avg_fill_price,"
    " kis_order_no, org_no, ref_price, signal_price, slippage_pct, fill_source, origin, message, reject_code,"
    " holdings_before, cycle_id, created_at, updated_at, submitted_at, broker_time, last_checked_at, lookup,"
    " reason, extra"
)


def _row_to_order(r) -> Order:
    d = dict(r)
    d["extra"] = json.loads(d.get("extra") or "{}")
    d["qty"] = int(d["qty"])
    d["filled_qty"] = int(d["filled_qty"] or 0)
    return Order(**d)


def now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).astimezone(UTC).isoformat()


class OrderBook:
    """orders 테이블의 live 주문(상태 기계) 접근. 모든 상태 변경은 `transition` 하나로만 한다."""

    def __init__(self, store, environment: str):
        self.store = store
        self.conn = store.conn
        self.user_id = store.user_id
        self.environment = environment

    # ── 생성 ────────────────────────────────────────────────────────────
    def next_seq(self, symbol: str, side: str, day: str) -> int:
        rows = self.conn.execute(
            "SELECT created_at FROM orders WHERE user_id = ? AND symbol = ? AND side = ? AND client_order_id IS NOT NULL",
            (self.user_id, symbol, side),
        ).fetchall()
        return 1 + sum(1 for r in rows if kst_date(r["created_at"]) == day)

    def create_pending(
        self,
        *,
        symbol: str,
        name: str,
        side: str,
        qty: int,
        limit_price: float | None,
        ref_price: float | None,
        signal_price: float | None,
        holdings_before: int | None,
        cycle_id: str | None,
        reason: str = "",
        origin: str = "auto",
        now: datetime | None = None,
        extra: dict | None = None,
    ) -> Order:
        """PENDING 행을 **커밋**하고 돌려준다(전송 전, F-O2)."""
        if side not in ("buy", "sell"):
            raise ValueError(f"알 수 없는 주문 방향: {side}")
        if int(qty) <= 0:
            raise ValueError("주문 수량은 1 이상")
        ts = now_iso(now)
        day = kst_date(ts)
        with self.conn:
            seq = self.next_seq(symbol, side, day)
            coid = make_client_order_id(self.user_id, symbol, side, day, seq)
            cur = self.conn.execute(
                "INSERT INTO orders (user_id, client_order_id, environment, symbol, name, side, qty, limit_price, price,"
                " status, filled_qty, origin, reason, cycle_id, extra, created_at, updated_at, ref_price, signal_price,"
                " holdings_before, message)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, '')",
                (
                    self.user_id,
                    coid,
                    self.environment,
                    symbol,
                    name,
                    side,
                    int(qty),
                    limit_price,
                    float(limit_price or ref_price or 0),
                    PENDING,
                    origin,
                    reason,
                    cycle_id,
                    json.dumps(extra or {}, ensure_ascii=False),
                    ts,
                    ts,
                    ref_price,
                    signal_price,
                    holdings_before,
                ),
            )
        return self.get(cur.lastrowid)

    # ── 조회 ────────────────────────────────────────────────────────────
    def get(self, order_id: int) -> Order:
        r = self.conn.execute(f"SELECT {_COLUMNS} FROM orders WHERE id = ?", (order_id,)).fetchone()
        if r is None:
            raise KeyError(order_id)
        return _row_to_order(r)

    def by_coid(self, coid: str) -> Order | None:
        r = self.conn.execute(f"SELECT {_COLUMNS} FROM orders WHERE client_order_id = ?", (coid,)).fetchone()
        return _row_to_order(r) if r else None

    def list(self, statuses: tuple[str, ...] | None = None, *, side: str | None = None, symbol: str | None = None):
        sql = f"SELECT {_COLUMNS} FROM orders WHERE user_id = ? AND environment = ? AND client_order_id IS NOT NULL"
        params: list[Any] = [self.user_id, self.environment]
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            params += list(statuses)
        if side:
            sql += " AND side = ?"
            params.append(side)
        if symbol:
            sql += " AND symbol = ?"
            params.append(symbol)
        sql += " ORDER BY id"
        return [_row_to_order(r) for r in self.conn.execute(sql, params)]

    def open_orders(self) -> list[Order]:
        """확인 대상: 마지막 확인 시각이 오래된 순(없으면 맨 앞) → 생성 순. 과거 미확정 주문이 뒤를 굶기지 않게 순환."""
        rows = self.list(OPEN)
        return sorted(rows, key=lambda o: (o.last_checked_at or "", o.created_at, o.id))

    def claimed_order_nos(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT kis_order_no FROM orders WHERE user_id = ? AND environment = ? AND kis_order_no IS NOT NULL",
            (self.user_id, self.environment),
        )
        return {str(r[0]) for r in rows if r[0]}

    # ── 변경 ────────────────────────────────────────────────────────────
    def transition(self, order: Order, status: str, *, now: datetime | None = None, **fields) -> Order:
        """상태 전이 + 필드 갱신을 한 트랜잭션으로. 금지 전이·체결 수량 감소·초과는 예외."""
        check_transition(order.status, status)
        if status == order.status and status not in (PARTIALLY_FILLED, CANCEL_REQUESTED, UNKNOWN):
            raise InvalidTransition(f"같은 상태 갱신 불가: {status}")
        filled = int(fields.get("filled_qty", order.filled_qty))
        if filled < order.filled_qty:
            raise InvalidTransition(f"체결 수량 감소 {order.filled_qty} → {filled}")
        if filled > order.qty:
            raise InvalidTransition(f"체결 수량 {filled} > 주문 수량 {order.qty}")
        if status == FILLED and filled != order.qty:
            raise InvalidTransition(f"FILLED 인데 체결 수량 {filled} ≠ 주문 수량 {order.qty}")
        if status == PARTIALLY_FILLED and not 0 < filled < order.qty:
            raise InvalidTransition(f"PARTIALLY_FILLED 인데 체결 수량 {filled}/{order.qty}")
        return self._update(order, status=status, now=now, **fields)

    def touch(self, order: Order, *, now: datetime | None = None, **fields) -> Order:
        """상태는 그대로 두고 확인 시각·메모 등만 갱신(체결 수량은 바꾸지 않는다)."""
        if "status" in fields or "filled_qty" in fields:
            raise ValueError("touch 로 상태·체결 수량을 바꿀 수 없다 — transition 사용")
        return self._update(order, now=now, **fields)

    _UPDATABLE = {
        "status",
        "filled_qty",
        "avg_fill_price",
        "kis_order_no",
        "org_no",
        "slippage_pct",
        "fill_source",
        "message",
        "reject_code",
        "submitted_at",
        "broker_time",
        "last_checked_at",
        "lookup",
        "limit_price",
        "extra",
    }

    def _update(self, order: Order, *, now: datetime | None = None, **fields) -> Order:
        unknown = set(fields) - self._UPDATABLE
        if unknown:
            raise ValueError(f"갱신할 수 없는 필드: {sorted(unknown)}")
        if "message" in fields:
            fields["message"] = str(fields["message"] or "")[:300]
        if "extra" in fields:
            fields["extra"] = json.dumps({**order.extra, **(fields["extra"] or {})}, ensure_ascii=False)
        fields["updated_at"] = now_iso(now)
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.conn:
            self.conn.execute(f"UPDATE orders SET {sets} WHERE id = ?", (*fields.values(), order.id))
        return self.get(order.id)


__all__ = [
    "ACCEPTED",
    "CANCELLABLE",
    "CANCELLED",
    "CANCEL_REQUESTED",
    "FILLED",
    "InvalidTransition",
    "LOST",
    "OPEN",
    "Order",
    "OrderBook",
    "PARTIALLY_FILLED",
    "PENDING",
    "REJECTED",
    "SELL_RESERVING",
    "STATUSES",
    "TERMINAL",
    "TRANSITIONS",
    "UNKNOWN",
    "can_transition",
    "check_transition",
    "make_client_order_id",
    "status_for_fill",
]
