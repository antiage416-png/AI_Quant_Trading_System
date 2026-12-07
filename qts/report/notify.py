"""알림 — 로그 + 감사 로그(events) + 선택 채널(텔레그램, PRD §5).

alert()   사람이 봐야 하는 문제(거부·미확인·LOST·비상정지). events kind=alert → queries.risk_status.recent_alerts
notice()  정상 소식(체결·일일 요약). events kind=notice
채널은 accepts(kind) 가 참인 것만 받는다(텔레그램: 체결·비상정지·LOST·일일 요약). 채널 실패는 흐름을 막지 않는다.
메시지에 키·계좌번호를 넣지 않는다(호출자 책임 + scrub).
"""

from __future__ import annotations

import logging

from ..broker.base import scrub

logger = logging.getLogger("qts.alert")


class Notifier:
    def __init__(self, store=None, channels: list | None = None):
        self.store = store
        self.channels = list(channels or [])
        self.sent: list[dict] = []  # 이번 프로세스에서 보낸 알림(테스트·요약용)

    def alert(self, kind: str, message: str, **detail) -> None:
        self._emit("alert", logging.WARNING, kind, message, detail)

    def notice(self, kind: str, message: str, **detail) -> None:
        self._emit("notice", logging.INFO, kind, message, detail)

    def _emit(self, event: str, level: int, kind: str, message: str, detail: dict) -> None:
        text = scrub(message)
        item = {"kind": kind, "message": text, **detail}
        self.sent.append(item)
        logger.log(level, "[알림:%s] %s", kind, text)
        if self.store is not None:
            try:
                self.store.log_event(event, item)
            except Exception as exc:  # 감사 로그 실패가 주문 처리 흐름을 멈추지 않게(위험 상태 저장은 별도 검사)
                logger.error("알림 기록 실패: %s", exc)
        for ch in self.channels:
            try:
                if getattr(ch, "accepts", lambda _k: True)(kind):
                    ch.send(f"{kind}: {text}")
            except Exception as exc:
                logger.error("알림 채널 실패: %s", exc)


def build_notifier(settings, store=None) -> Notifier:
    """텔레그램 토큰·채팅 ID 가 모두 있으면 채널을 붙인다."""
    channels = []
    if settings.telegram_bot_token and settings.telegram_chat_id:
        from .telegram import TelegramChannel

        channels.append(
            TelegramChannel(
                settings.telegram_bot_token,
                settings.telegram_chat_id,
                label=f"qts {settings.run_mode}",
                secrets=(settings.kis_app_key, settings.kis_app_secret, settings.kis_account_no),
            )
        )
    return Notifier(store, channels)


__all__ = ["Notifier", "build_notifier"]
