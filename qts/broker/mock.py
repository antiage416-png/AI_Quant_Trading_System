"""모의 브로커(MockBroker) — KIS 키 없이 live 주문 경로 전체(PENDING → 접수 → 체결 확인 → 잔고)를 돌린다.

qts 에서 새로 작성(원본 local-py MockBroker 는 로그만 남기고 잔고가 비어 있었다 → F-O7 잔고 검증을 통과할 수 없음).

동작
  - 현금·보유·당일 주문 목록을 가진다. `state_path` 를 주면 JSON 파일로 저장해 프로세스를 다시 띄워도 이어진다
    (`qts run-day --mode live --broker mock` → `qts confirm` 처럼 명령을 나눠 실행해도 같은 계좌).
  - 주문 검증: 호가 단위(F-O4), 매수 = 주문가능 현금(미체결 매수 대금 차감), 매도 = 매도가능 수량(미체결 매도 차감).
  - 체결: `fill_policy` — immediate(다음 조회 때 지정가 전량 체결) / never(미체결 유지) / partial(절반 → 다음 조회 나머지).
  - `hide_fills=True` 면 KIS 모의투자처럼 today_orders() 가 빈 목록 → 보유수량 추정(F-O6) 경로를 탄다.
  - 장애 주입 `inject(kind)`: timeout_accept(접수됐지만 응답 유실) / timeout_drop(전송 실패, 접수 안 됨) /
    reject(거부) / cancel_fail(취소 거부) / balance_error(잔고 조회 실패) / list_error(주문 목록 조회 실패).
  - 날짜가 바뀌면 전날 미체결 주문은 소멸(KRX 당일 주문)한다.
수수료·세금은 계산하지 않는다(수량 대조용). 실제 체결 가격 모형은 백테스트 엔진(qts/backtest)이 담당한다.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from ..data.universe import STOCK_MAP
from . import tick
from .base import BalanceError, BrokerError, OrderRejected, OrderUncertain, code6

logger = logging.getLogger(__name__)
KST = timezone(timedelta(hours=9))

FILL_POLICIES = ("immediate", "never", "partial")


def _name(code: str) -> str:
    for sym, s in STOCK_MAP.items():
        if code6(sym) == code:
            return s["name"]
    return code


class MockBroker:
    environment = "mock"

    def __init__(
        self,
        initial_cash: float = 10_000_000.0,
        *,
        state_path: Path | None = None,
        fill_policy: str = "immediate",
        hide_fills: bool = False,
        clock: Callable[[], datetime] | None = None,
        price_fn: Callable[[str], float | None] | None = None,
    ):
        if fill_policy not in FILL_POLICIES:
            raise ValueError(f"fill_policy: {FILL_POLICIES}")
        self.state_path = Path(state_path) if state_path else None
        self.fill_policy = fill_policy
        self.hide_fills = hide_fills
        self.clock = clock or (lambda: datetime.now(UTC))
        self.price_fn = price_fn
        self.faults: list[str] = []
        self._last_process = ""
        self.calls: list[tuple] = []  # (메서드, 인자) — 테스트 확인용
        self.state = {"cash": float(initial_cash), "holdings": {}, "orders": [], "seq": 0, "day": ""}
        if self.state_path and self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    # ── 상태 ────────────────────────────────────────────────────────────
    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def inject(self, *kinds: str) -> None:
        self.faults.extend(kinds)

    def _take_fault(self, kind: str) -> bool:
        if kind in self.faults:
            self.faults.remove(kind)
            return True
        return False

    def _now(self) -> datetime:
        return self.clock().astimezone(KST)

    def _roll_day(self) -> None:
        today = self._now().strftime("%Y%m%d")
        if self.state.get("day") == today:
            return
        for o in self.state["orders"]:
            if o["day"] != today and o["remaining_qty"] > 0 and not o["cancelled"]:
                o["cancelled"] = True  # 당일 주문 소멸
        self.state["orders"] = [o for o in self.state["orders"] if o["day"] >= self._days_ago(7)]
        self.state["day"] = today

    def _days_ago(self, n: int) -> str:
        return (self._now() - timedelta(days=n)).strftime("%Y%m%d")

    def _open(self, side: str, code: str | None = None) -> list[dict]:
        return [
            o
            for o in self.state["orders"]
            if o["side"] == side
            and o["remaining_qty"] > 0
            and not o["cancelled"]
            and (code is None or o["symbol"] == code)
        ]

    def _fill(self, o: dict, qty: int) -> None:
        if qty <= 0:
            return
        code, price = o["symbol"], float(o["price"])
        h = self.state["holdings"].get(code) or {"quantity": 0, "avg_price": 0.0, "last": price}
        if o["side"] == "buy":
            new_q = h["quantity"] + qty
            h["avg_price"] = (h["avg_price"] * h["quantity"] + price * qty) / new_q
            h["quantity"] = new_q
            self.state["cash"] -= price * qty
        else:
            h["quantity"] -= qty
            self.state["cash"] += price * qty
        h["last"] = price
        if h["quantity"] > 0:
            self.state["holdings"][code] = h
        else:
            self.state["holdings"].pop(code, None)
        prev = o["filled_qty"]
        o["avg_price"] = (o["avg_price"] * prev + price * qty) / (prev + qty)
        o["filled_qty"] = prev + qty
        o["remaining_qty"] = o["qty"] - o["filled_qty"]

    def process(self) -> None:
        """대기 주문 체결(조회 시마다 부른다)."""
        self._roll_day()
        now = self._now().isoformat()
        if self.fill_policy == "never" or now == self._last_process:
            return  # 같은 시각에 두 번 조회해도(목록 + 잔고) 체결은 한 번만 진행
        self._last_process = now
        for o in self.state["orders"]:
            if o["cancelled"] or o["remaining_qty"] <= 0:
                continue
            if self.fill_policy == "immediate":
                self._fill(o, o["remaining_qty"])
            else:  # partial
                self._fill(o, max(1, o["qty"] // 2) if o["filled_qty"] == 0 else o["remaining_qty"])
        self._save()

    # ── 브로커 인터페이스 ───────────────────────────────────────────────
    def place_order(self, symbol: str, side: str, quantity: int, price: float, order_type: str = "LIMIT") -> dict:
        self.calls.append(("place_order", symbol, side, int(quantity), price))
        self._roll_day()
        code, qty = code6(symbol), int(quantity)
        if self._take_fault("timeout_drop"):
            raise OrderUncertain("[MOCK] 전송 타임아웃(접수 안 됨)")
        if self._take_fault("reject"):
            raise OrderRejected("[MOCK] 주문 거부 [APBK0000] 모의 거부", code="APBK0000", rt_cd="1")
        if side not in ("buy", "sell") or qty <= 0:
            raise OrderRejected(f"[MOCK] 잘못된 주문 {side} x{qty}", code="INVALID")
        if not tick.is_on_tick(price):
            raise OrderRejected(f"[MOCK] 호가 단위 불일치 {price}", code="TICK")
        if side == "buy":
            reserved = sum(o["remaining_qty"] * o["price"] for o in self._open("buy"))
            if price * qty > self.state["cash"] - reserved + 1e-6:
                raise OrderRejected("[MOCK] 주문가능금액 부족", code="APBK0952")
        else:
            held = int((self.state["holdings"].get(code) or {}).get("quantity", 0))
            reserved = sum(o["remaining_qty"] for o in self._open("sell", code))
            if qty > held - reserved:
                raise OrderRejected("[MOCK] 매도가능수량 부족", code="APBK0400")
        self.state["seq"] += 1
        now = self._now()
        order_no = f"{self.state['seq']:010d}"
        self.state["orders"].append(
            {
                "order_no": order_no,
                "org_no": "00950",
                "symbol": code,
                "side": side,
                "qty": qty,
                "price": float(price),
                "filled_qty": 0,
                "avg_price": 0.0,
                "remaining_qty": qty,
                "cancelled": False,
                "rejected": False,
                "order_time": now.strftime("%H%M%S"),
                "day": now.strftime("%Y%m%d"),
            }
        )
        self._save()
        if self._take_fault("timeout_accept"):
            raise OrderUncertain("[MOCK] 응답 타임아웃(실제로는 접수됨)")
        logger.info("[MOCK 주문] %s %s %d주 @%s → %s", side.upper(), code, qty, f"{price:,.0f}", order_no)
        return {
            "status": "submitted",
            "broker": "mock",
            "environment": "mock",
            "order_no": order_no,
            "org_no": "00950",
            "order_time": now.strftime("%H%M%S"),
            "order_type": order_type,
            "message": f"[MOCK] {side.upper()} {code} {qty}주 @{price:,.0f} 접수",
        }

    def today_orders(self, day: str | None = None) -> list[dict]:
        self.calls.append(("today_orders",))
        if self._take_fault("list_error"):
            raise BrokerError("[MOCK] 주문 목록 조회 실패")
        self.process()
        if self.hide_fills:
            return []
        want = day or self._now().strftime("%Y%m%d")
        return [{k: v for k, v in o.items() if k != "day"} for o in self.state["orders"] if o["day"] == want]

    def cancel_order(self, order_no: str, org_no: str | None = None, qty: int = 0) -> dict:
        self.calls.append(("cancel_order", str(order_no)))
        if self._take_fault("cancel_fail"):
            raise OrderRejected("[MOCK] 취소 거부", code="APBK9999")
        self._roll_day()
        for o in self.state["orders"]:
            if str(o["order_no"]).lstrip("0") == str(order_no).lstrip("0"):
                if o["cancelled"] or o["remaining_qty"] <= 0:
                    raise OrderRejected("[MOCK] 취소 가능 수량 없음", code="APBK0918")
                o["cancelled"] = True
                self._save()
                return {"order_no": o["order_no"], "message": "[MOCK] 취소 완료"}
        raise OrderRejected(f"[MOCK] 주문 없음 {order_no}", code="APBK0913")

    def balance(self) -> dict:
        self.calls.append(("balance",))
        if self._take_fault("balance_error"):
            raise BalanceError("[MOCK] 잔고 조회 실패")
        self.process()
        holdings, value = [], 0.0
        for code, h in self.state["holdings"].items():
            px = (self.price_fn(code) if self.price_fn else None) or h.get("last") or h["avg_price"]
            reserved = sum(o["remaining_qty"] for o in self._open("sell", code))
            holdings.append(
                {
                    "symbol": code,
                    "name": _name(code),
                    "quantity": int(h["quantity"]),
                    "sellable_qty": max(0, int(h["quantity"]) - reserved),
                    "avg_price": round(float(h["avg_price"]), 4),
                    "current_price": float(px),
                    "eval_amount": float(px) * int(h["quantity"]),
                }
            )
            value += float(px) * int(h["quantity"])
        return {
            "cash": round(self.state["cash"], 2),
            "total_eval": round(self.state["cash"] + value, 2),
            "holdings": holdings,
            "environment": "mock",
        }

    def quote(self, symbol: str) -> dict:
        code = code6(symbol)
        px = self.price_fn(code) if self.price_fn else None
        if not px:
            h = self.state["holdings"].get(code)
            px = h.get("last") if h else None
        if not px:
            raise BrokerError(f"[MOCK] 현재가 없음 {symbol}")
        return {"symbol": symbol, "price": float(px), "source": "mock"}


__all__ = ["FILL_POLICIES", "MockBroker"]
