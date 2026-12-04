# 출처: lumina-invest app/services/auto_trade.py _validated_kis_balance @ 3459717 (잔고 검증 규칙)
# 변경: 게이트웨이 필드 이름(totalEvalAmount …) → qts 정규화 필드, 매도가능 수량 검사, 오류 분류 예외 추가.
"""브로커 공통 — 오류 분류·정규화된 잔고 검증·민감 정보 가리기.

브로커(KIS·Mock) 메서드가 돌려주는 정규화 모양
  place_order(symbol, side, qty, price) → {"order_no", "org_no", "order_time", "message", "status": "submitted"}
      실패: OrderRejected(확실히 접수 안 됨) / OrderUncertain(접수 여부 모름: 타임아웃·네트워크·5xx 본문 없음)
  today_orders() → [{"order_no", "org_no", "symbol"(6자리), "side", "qty", "price", "filled_qty", "avg_price",
                     "remaining_qty", "cancelled", "rejected", "order_time"(HHMMSS)}]
  cancel_order(order_no, org_no, qty) → {"order_no", "message"}
  balance() → {"cash", "total_eval", "holdings": [{"symbol"(6자리), "name", "quantity", "sellable_qty",
               "avg_price", "current_price", "eval_amount"}], "environment"}
"""

from __future__ import annotations

import math
import re


class BrokerError(Exception):
    pass


class OrderRejected(BrokerError):
    """브로커가 주문을 확실히 거부했다(rt_cd≠0 등). 접수되지 않았으므로 REJECTED."""

    def __init__(self, message: str, code: str = "", rt_cd: str = ""):
        super().__init__(message)
        self.code = code
        self.rt_cd = rt_cd


class OrderUncertain(BrokerError):
    """전송 결과를 모른다(타임아웃·연결 끊김·본문 없는 5xx). 접수됐을 수 있으므로 UNKNOWN(F-O3)."""


class BalanceError(BrokerError):
    """잔고 응답이 비정상 — 빈 계좌로 간주하지 않고 주문을 보류한다(F-O7)."""


def code6(symbol: str) -> str:
    s = str(symbol or "").strip().upper()
    for suffix in (".KS", ".KQ"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def _num(value, what: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise BalanceError(f"{what} 값이 숫자가 아님: {value!r}") from exc
    if not math.isfinite(x):
        raise BalanceError(f"{what} 값이 유한하지 않음: {value!r}")
    return x


def validate_balance(balance) -> dict[str, dict]:
    """잔고 검증(F-O7). 보유 목록 누락·평가액 ≤ 0·현금 음수·음수 수량·매도가능 > 보유 = 오류.

    반환: 6자리 코드 → 보유 dict (수량 0 은 뺀다).
    """
    if not isinstance(balance, dict):
        raise BalanceError("잔고 응답이 dict 가 아님")
    holdings = balance.get("holdings")
    if not isinstance(holdings, list):
        raise BalanceError("잔고 응답에 보유종목(holdings) 목록이 없음")
    total = _num(balance.get("total_eval"), "총평가액")
    cash = _num(balance.get("cash"), "현금")
    if total <= 0:
        raise BalanceError(f"총평가액 {total:,.0f} ≤ 0 — 계좌 확인 불가")
    if cash < 0:
        raise BalanceError(f"현금 {cash:,.0f} < 0")
    out: dict[str, dict] = {}
    for h in holdings:
        if not isinstance(h, dict):
            raise BalanceError("보유종목 항목이 dict 가 아님")
        code = code6(h.get("symbol", ""))
        if len(code) != 6:
            raise BalanceError(f"보유종목 코드 비정상: {h.get('symbol')!r}")
        qty = _num(h.get("quantity"), f"{code} 수량")
        if qty < 0 or qty != int(qty):
            raise BalanceError(f"{code} 보유 수량 비정상: {qty}")
        sellable = _num(h.get("sellable_qty", qty), f"{code} 매도가능 수량")
        if sellable < 0 or sellable > qty:
            raise BalanceError(f"{code} 매도가능 수량 비정상: {sellable} (보유 {qty})")
        if code in out:
            raise BalanceError(f"보유종목 중복: {code}")
        if qty > 0:
            out[code] = {**h, "symbol": code, "quantity": int(qty), "sellable_qty": int(sellable)}
    return out


_SECRET_PARAM = re.compile(r"(CANO|ACNT_PRDT_CD|appkey|appsecret|authorization|access_token)=([^&\s]+)", re.I)


def mask_account(account_no: str) -> str:
    a = str(account_no or "")
    return a[:2] + "*" * max(0, len(a) - 4) + a[-2:] if len(a) > 4 else "*" * len(a)


def scrub(text: str, *secrets: str) -> str:
    """로그·예외 메시지에서 계좌번호·키·토큰을 가린다(CLAUDE.md 안전 규칙)."""
    out = _SECRET_PARAM.sub(lambda m: f"{m.group(1)}=***", str(text))
    for s in secrets:
        if s and len(s) >= 4:
            out = out.replace(s, "***")
    return out


__all__ = [
    "BalanceError",
    "BrokerError",
    "OrderRejected",
    "OrderUncertain",
    "code6",
    "mask_account",
    "scrub",
    "validate_balance",
]
