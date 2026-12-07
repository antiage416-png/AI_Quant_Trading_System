"""실전 한도(config/live.json). 파일이 없거나 값이 이상하면 주문하지 않는다(기본값으로 넘어가지 않음)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..broker import orders as O
from ..config import CONFIG_DIR

LIVE_CONFIG = CONFIG_DIR / "live.json"
KEYS = ("max_order_krw", "max_daily_krw", "max_orders_per_day", "max_positions")


class LiveConfigError(ValueError):
    pass


@dataclass(frozen=True)
class LiveLimits:
    """필드 기본값 = 승인된 기본 한도. 여기보다 큰 값은 '상향'으로 기록한다."""

    max_order_krw: int = 500_000
    max_daily_krw: int = 2_000_000
    max_orders_per_day: int = 5
    max_positions: int = 3


def load_live_config(path: Path | None = None) -> dict:
    p = path or LIVE_CONFIG
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LiveConfigError(f"실전 설정을 읽을 수 없습니다({p.name}): {exc}") from None
    if not isinstance(raw, dict):
        raise LiveConfigError(f"실전 설정 형식 오류({p.name})")
    return raw


def load_limits(path: Path | None = None) -> LiveLimits:
    raw = load_live_config(path).get("limits")
    if not isinstance(raw, dict):
        raise LiveConfigError("실전 설정에 limits 가 없습니다")
    values = {}
    for k in KEYS:
        v = raw.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise LiveConfigError(f"실전 한도 {k} 는 1 이상 정수여야 합니다: {v!r}")
        values[k] = v
    return LiveLimits(**values)


def sync_limits(store, limits: LiveLimits) -> list[str]:
    """지난번에 본 한도(처음이면 기본값)와 비교해 달라졌으면 events 에 남긴다. 상향된 항목 이름을 돌려준다."""
    before = {**asdict(LiveLimits()), **(store.risk.get("live_limits") or {})}
    after = asdict(limits)
    raised = [k for k in KEYS if after[k] > before[k]]
    if after != before:
        store.log_event("live_limits_changed", {"before": before, "after": after, "raised": raised})
        store.risk["live_limits"] = after
        store.save()
    return raised


def check_order(book: O.OrderBook, limits: LiveLimits, *, symbol: str, side: str, amount: float, day: str):
    """한도 위반이면 (코드, 사유), 통과면 None. 오늘 낸 주문은 DB 에서 세므로 사이클을 여러 번 돌려도 이어진다.

    거부(REJECTED)만 빼고 모두 센다 — 취소·미확인·LOST 도 낸 주문이다(보수적). 매수·매도를 합친다.
    """
    if amount <= 0:
        return "live_amount", "주문 금액 0 이하"
    if amount > limits.max_order_krw:
        return "live_max_order", f"실전 1회 주문 한도 초과: {amount:,.0f} > {limits.max_order_krw:,}원"
    rows = book.list()
    today = [o for o in rows if o.day == day and o.status != O.REJECTED]
    spent = sum(o.qty * float(o.limit_price or o.ref_price or 0) for o in today)
    if spent + amount > limits.max_daily_krw:
        return "live_max_daily", f"실전 일 주문 총액 한도 초과: {spent + amount:,.0f} > {limits.max_daily_krw:,}원"
    if len(today) >= limits.max_orders_per_day:
        return "live_max_orders", f"실전 일 주문 수 한도: 오늘 {len(today)}건 ≥ {limits.max_orders_per_day}건"
    if side == "buy":
        qty: dict[str, int] = {}
        for o in rows:
            qty[o.symbol] = qty.get(o.symbol, 0) + (o.filled_qty if o.side == "buy" else -o.filled_qty)
        held = {s for s, q in qty.items() if q > 0}
        held |= {o.symbol for o in rows if o.side == "buy" and o.status in (*O.OPEN, O.LOST)}
        if symbol not in held and len(held) >= limits.max_positions:
            return "live_max_positions", f"실전 보유 종목 수 한도: {len(held)}개 ≥ {limits.max_positions}개"
    return None
