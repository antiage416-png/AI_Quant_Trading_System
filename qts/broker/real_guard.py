"""실전(real) 안전장치 (PRD F-O9) — M4 에서는 **코드와 테스트만**. 실행 경로는 막혀 있다.

1. 빌드 잠금: REAL_TRADING_UNLOCKED = False 인 동안 build_broker 는 실전 클라이언트를 만들지 않는다.
   M6 실전 전환 절차(모의 20거래일 무사고 + 괴리 측정) 때 사람이 이 상수를 바꾸는 커밋을 따로 만든다.
2. 2중 확인: 설정 KIS_REAL_ENABLED=true **그리고** CLI 확인 문구 정확히 일치(config/orders.json real_limits).
3. 금액 한도: 1회 주문 금액 ≤ max_order_krw, 당일 실전 주문 총액(접수 기준) ≤ max_daily_krw.
4. 호출 간격: KISClient 의 min_call_interval_sec(config/kis.json).
"""

from __future__ import annotations

from .base import BrokerError
from .settings import OrderConfig

REAL_TRADING_UNLOCKED = False  # M6 전까지 False. 테스트 편의로 바꾸지 않는다(CLAUDE.md 안전 규칙).


class RealTradingBlocked(BrokerError):
    pass


def confirm_real_switch(settings, phrase: str | None, cfg: OrderConfig | None = None) -> bool:
    """설정 + 확인 문구 2중 확인. 둘 다 맞아야 True(그래도 빌드 잠금이 풀려 있어야 실제로 쓸 수 있다)."""
    cfg = cfg or OrderConfig.load()
    return bool(getattr(settings, "kis_real_enabled", False)) and (phrase or "").strip() == cfg.real_confirm_phrase


def require_real_allowed(settings, phrase: str | None, cfg: OrderConfig | None = None) -> None:
    if not REAL_TRADING_UNLOCKED:
        raise RealTradingBlocked(
            "실전 계좌(KIS_PAPER=false) 주문은 차단되어 있습니다 — M6 실전 전환 절차 전까지 사용 불가"
        )
    if not confirm_real_switch(settings, phrase, cfg):
        raise RealTradingBlocked("실전 전환 2중 확인 실패: KIS_REAL_ENABLED=true 와 확인 문구가 모두 필요합니다")


def check_real_order(amount: float, spent_today: float, cfg: OrderConfig | None = None) -> str | None:
    """실전 금액 한도. 위반이면 사유 문자열, 통과면 None."""
    cfg = cfg or OrderConfig.load()
    if amount <= 0:
        return "주문 금액 0 이하"
    if amount > cfg.real_max_order_krw:
        return f"실전 1회 주문 한도 초과: {amount:,.0f} > {cfg.real_max_order_krw:,.0f}원"
    if spent_today + amount > cfg.real_max_daily_krw:
        return f"실전 일 주문 총액 한도 초과: {spent_today + amount:,.0f} > {cfg.real_max_daily_krw:,.0f}원"
    return None


__all__ = [
    "REAL_TRADING_UNLOCKED",
    "RealTradingBlocked",
    "check_real_order",
    "confirm_real_switch",
    "require_real_allowed",
]
