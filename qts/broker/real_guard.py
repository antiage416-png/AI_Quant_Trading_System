"""실전(real) 브로커 잠금 (PRD F-O9). 주문 허용 여부의 나머지(3중 확인·사전 점검·한도)는 qts/live/.

1. 빌드 잠금: REAL_TRADING_UNLOCKED = False 인 동안 build_broker 는 실전 클라이언트를 만들지 않는다.
   실전을 시작할 때 **사용자가** 이 상수를 바꾸는 커밋을 따로 만든다(docs/runbook.md). Claude Code 는 바꾸지 않는다.
2. KIS_REAL_ENABLED=true 여야 실전 클라이언트를 만든다. 조회·취소는 이것으로 되고(비상정지 때 필요),
   신규 주문은 OrderManager 의 LiveGuard 를 통과해야 한다.
"""

from __future__ import annotations

from .base import BrokerError

REAL_TRADING_UNLOCKED = False  # 테스트 편의로 바꾸지 않는다(CLAUDE.md 안전 규칙).


class RealTradingBlocked(BrokerError):
    pass


class LiveOrderBlocked(RealTradingBlocked):
    """실전 주문이 제출 전에 막힘. code 는 사이클 로그 risk.skipped 의 사유 코드."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def require_real_allowed(settings) -> None:
    if not REAL_TRADING_UNLOCKED:
        raise RealTradingBlocked(
            "실전 계좌(KIS_PAPER=false)는 코드에서 차단되어 있습니다 — docs/runbook.md 의 실전 전환 절차를 보세요"
        )
    if not settings.kis_real_enabled:
        raise RealTradingBlocked("실전 계좌는 KIS_REAL_ENABLED=true 가 필요합니다")


__all__ = ["REAL_TRADING_UNLOCKED", "LiveOrderBlocked", "RealTradingBlocked", "require_real_allowed"]
