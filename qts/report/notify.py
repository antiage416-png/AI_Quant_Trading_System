"""알림 — 로그 + 감사 로그(events kind=alert). 텔레그램 등 외부 채널은 M5(PRD §5 '텔레그램 알림 선택').

외부 채널을 붙일 때는 `Notifier.channels` 에 send(text) 를 가진 객체를 넣는다. 채널 실패는 알림 기록을 막지 않는다.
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
        text = scrub(message)
        item = {"kind": kind, "message": text, **detail}
        self.sent.append(item)
        logger.warning("[알림:%s] %s", kind, text)
        if self.store is not None:
            try:
                self.store.log_event("alert", item)
            except Exception as exc:  # 감사 로그 실패가 주문 처리 흐름을 멈추지 않게(위험 상태 저장은 별도 검사)
                logger.error("알림 기록 실패: %s", exc)
        for ch in self.channels:
            try:
                ch.send(f"[qts:{kind}] {text}")
            except Exception as exc:
                logger.error("알림 채널 실패: %s", exc)


__all__ = ["Notifier"]
