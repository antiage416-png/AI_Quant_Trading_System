"""브로커 — KIS 클라이언트·Mock·호가 단위·주문 상태 기계 (PRD §3 broker/)."""

from __future__ import annotations

import logging

from .base import BalanceError, BrokerError, OrderRejected, OrderUncertain, validate_balance
from .kis import KISClient, build_market_client
from .mock import MockBroker
from .real_guard import RealTradingBlocked, require_real_allowed

logger = logging.getLogger(__name__)


def build_broker(settings):
    """live 모드에서 쓸 브로커. paper 모드면 None(내부 가상 장부만 기록).

    settings.broker: auto = 키가 있으면 KIS 모의, 없으면 MockBroker / mock = 항상 MockBroker / kis = KIS(키 필수).
    안전 규칙: 실전 서버(KIS_PAPER=false)는 real_guard 빌드 잠금 + KIS_REAL_ENABLED 를 통과해야 한다.
    신규 주문은 OrderManager 의 LiveGuard(3중 확인·사전 점검·한도)가 따로 막는다.
    """
    if settings.mode != "live":
        return None
    choice = getattr(settings, "broker", "auto")
    if choice == "mock":
        return MockBroker(settings.initial_capital, state_path=settings.data_dir / "mock_broker.json")
    if settings.kis_configured():
        if not settings.kis_paper:
            require_real_allowed(settings)
        return KISClient(
            settings.kis_app_key,
            settings.kis_app_secret,
            settings.kis_account_no,
            paper=settings.kis_paper,
            token_path=settings.data_dir / "kis_token.json",
            timeout=settings.http_timeout,
            real_orders=not settings.kis_paper,
        )
    if choice == "kis":
        raise BrokerError("--broker kis 지만 KIS 키가 없습니다 (.env 의 KIS_APP_KEY 등 확인)")
    logger.warning("live 모드지만 KIS 키가 없습니다 — 실주문 대신 MOCK 브로커를 씁니다 (.env 의 KIS_APP_KEY 등 확인)")
    return MockBroker(settings.initial_capital, state_path=settings.data_dir / "mock_broker.json")


__all__ = [
    "BalanceError",
    "BrokerError",
    "KISClient",
    "MockBroker",
    "OrderRejected",
    "OrderUncertain",
    "RealTradingBlocked",
    "build_broker",
    "build_market_client",
    "validate_balance",
]
