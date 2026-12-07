# 출처: lumina-invest app/services/notification.py send_telegram @ 3459717
# 변경: httpx 비동기 → 표준 라이브러리 동기, HTML parse_mode 제거(메시지 안의 < & 로 전송이 실패함),
#       예외에 URL(봇 토큰 포함)이 찍히지 않게 함.
"""텔레그램 알림 채널(선택). TELEGRAM_BOT_TOKEN·TELEGRAM_CHAT_ID 가 둘 다 있을 때만 쓴다."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable

from ..broker.base import scrub

MAX_LEN = 4000  # 텔레그램 한도 4096


def _post(url: str, body: dict, timeout: float) -> int:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status


class TelegramChannel:
    KINDS = frozenset({"fill", "halt", "order_lost", "daily_summary"})

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        label: str = "qts",
        secrets: tuple[str, ...] = (),
        post: Callable[[str, dict, float], int] = _post,
        timeout: float = 10.0,
    ):
        self._token, self._chat_id, self.label = token, chat_id, label
        self._secrets = tuple(s for s in (token, *secrets) if s)
        self._post, self._timeout = post, timeout

    def accepts(self, kind: str) -> bool:
        return kind in self.KINDS

    def send(self, text: str) -> None:
        message = scrub(f"[{self.label}] {text}", *self._secrets)[:MAX_LEN]
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        error = None
        try:
            status = self._post(url, {"chat_id": self._chat_id, "text": message}, self._timeout)
            if status != 200:
                error = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001 - 원래 예외에는 토큰이 든 URL 이 있을 수 있다
            error = scrub(f"{type(exc).__name__}: {exc}", *self._secrets)
        if error:
            raise RuntimeError(f"텔레그램 전송 실패: {error}")


__all__ = ["TelegramChannel"]
