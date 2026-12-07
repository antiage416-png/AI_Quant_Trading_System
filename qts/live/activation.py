"""실전 전환 스위치 — `qts live enable / disable`.

활성화 = 세 가지가 모두 맞아야 한다:
  (a) 설정: run_mode 가 kis_live (QUANT_MODE=live, KIS_PAPER=false, 키 있음) 이고 KIS_REAL_ENABLED=true
  (b) 환경변수 QTS_LIVE_CONFIRM=I-UNDERSTAND
  (c) CLI 에서 계좌 8자리의 끝 4자리 입력
여기에 PRD §7 M6 진입 조건(readiness 통과)을 더 요구한다. 활성화 뒤에도 주문할 때마다 (a)·(b)와 계좌가 그대로인지 다시 본다.
기록에 계좌번호를 남기지 않는다. 앱 시크릿을 키로 한 HMAC 만 저장한다 → 계좌나 키가 바뀌면 자동으로 꺼진다.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from datetime import UTC, datetime

CONFIRM_ENV = "QTS_LIVE_CONFIRM"
CONFIRM_VALUE = "I-UNDERSTAND"


def _account(settings) -> str:
    return (settings.kis_account_no or "").replace("-", "")


def fingerprint(settings) -> str:
    msg = f"{settings.kis_app_key}|{_account(settings)}".encode()
    return hmac.new(settings.kis_app_secret.encode(), msg, hashlib.sha256).hexdigest()


def config_error(settings) -> str | None:
    if settings.run_mode != "kis_live":
        return f"설정이 kis_live 가 아닙니다(현재 {settings.run_mode}) — QUANT_MODE=live, KIS_PAPER=false, 실전 키 필요"
    if not settings.kis_real_enabled:
        return "KIS_REAL_ENABLED=true 가 아닙니다"
    return None


def env_confirmed(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(CONFIRM_ENV) == CONFIRM_VALUE


def enable(settings, store, last4: str, *, ready: bool, environ=None) -> list[str]:
    """실패 사유 목록(비어 있으면 활성화됨)."""
    failed = []
    if why := config_error(settings):
        failed.append(why)
    if not env_confirmed(environ):
        failed.append(f"환경변수 {CONFIRM_ENV} 확인 값이 없거나 다릅니다")
    cano = _account(settings)[:8]
    typed = (last4 or "").strip()
    if len(cano) != 8 or len(typed) != 4 or not hmac.compare_digest(typed.encode(), cano[-4:].encode()):
        failed.append("계좌 끝 4자리가 맞지 않습니다")
    if not ready:
        failed.append("진입 조건(qts live readiness) 미통과")
    if failed:
        store.log_event("live_enable_failed", {"reasons": failed})
        return failed
    store.risk["live"] = {"enabled_at": datetime.now(UTC).isoformat(), "fingerprint": fingerprint(settings)}
    store.save()
    store.log_event("live_enabled", {})
    return []


def disable(store) -> bool:
    """확인 없이 즉시 끈다. 원래 켜져 있었으면 True."""
    store.refresh_risk()
    was = store.risk.pop("live", None) is not None
    store.save()
    store.log_event("live_disabled", {"was_enabled": was})
    return was


def inactive_reason(settings, store, environ=None) -> str | None:
    """실전 주문을 낼 수 없는 이유. None = 활성."""
    if why := config_error(settings):
        return why
    if not env_confirmed(environ):
        return f"환경변수 {CONFIRM_ENV} 확인 값이 없거나 다릅니다"
    rec = store.risk.get("live")
    if not isinstance(rec, dict):
        return "실전이 활성화되지 않았습니다 — qts live enable"
    if not hmac.compare_digest(str(rec.get("fingerprint") or ""), fingerprint(settings)):
        return "활성화 뒤 계좌·키가 바뀌었습니다 — qts live enable 을 다시 하세요"
    return None
