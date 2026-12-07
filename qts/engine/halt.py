# 출처: lumina-invest app/services/auto_trade.py emergency_halt·cancel_open_live_orders @ 3459717
# 변경: DB 행(BrokerSettings) 대신 SQLite risk_state, Celery 루프 정지 대신 auto_enabled=False 플래그(다음 사이클·run-day 가
#       읽고 멈춘다), 취소 대상 판정·주문번호 없는 주문 대조는 OrderManager.cancel_all. 위험 상태 저장이 실패해도 취소·알림은
#       계속한다(원본은 commit 실패 시 예외로 취소까지 못 감).
"""비상정지·해제 (PRD F-C4).

emergency_halt: kill switch ON + 사유 + 자동매매 OFF + 미체결 전량 취소 요청(실패해도 진행) + 알림 + events 기록.
resume        : 사유 필수. kill switch OFF + 자동매매 ON + events 기록.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from ..report.notify import Notifier

logger = logging.getLogger(__name__)


def emergency_halt(
    store, orders=None, reason: str = "수동 정지", *, source: str = "manual", day_pnl_pct=None, notifier=None
):
    reason = (reason or "수동 정지").strip()[:300]
    notifier = notifier or (orders.notifier if orders is not None else Notifier(store))
    summary: dict = {"reason": reason, "source": source, "day_pnl_pct": day_pnl_pct, "cancel": None, "errors": []}
    summary["environment"] = getattr(orders, "env", None)
    try:
        store.refresh_risk()
    except Exception as exc:  # noqa: BLE001
        logger.error("위험 상태 다시 읽기 실패: %s", exc)
    try:
        store.risk["kill_switch"] = True
        store.risk["halt_reason"] = reason
        store.risk["auto_enabled"] = False
        store.risk["halted_at"] = datetime.now(UTC).isoformat()
        store.save()
    except Exception as exc:  # noqa: BLE001 - 저장 실패해도 취소·알림은 계속(정지는 메모리 플래그로도 유지)
        summary["errors"].append(f"위험 상태 저장 실패: {exc}")
        logger.error("비상정지 상태 저장 실패: %s", exc)
    if orders is not None:
        try:
            summary["cancel"] = orders.cancel_all(reason)
        except Exception as exc:  # noqa: BLE001
            summary["errors"].append(f"미체결 취소 처리 실패: {exc}")
            logger.exception("비상정지 중 미체결 취소 실패")
    c = summary["cancel"] or {}
    notifier.alert(
        "halt",
        f"자동매매 비상정지({source}): {reason} — 취소 요청 {c.get('requested', 0)}건 / 실패 {c.get('failed', 0)}건"
        f" / 미확인 {c.get('unresolved', 0)}건",
        day_pnl_pct=day_pnl_pct,
    )
    try:
        store.log_event("halt", summary)
    except Exception as exc:  # noqa: BLE001
        logger.error("비상정지 감사 로그 실패: %s", exc)
    logger.warning("자동매매 비상 정지: %s", reason)
    return summary


def resume(store, reason: str) -> None:
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("해제 사유(--reason)가 필요합니다")
    store.refresh_risk()
    store.risk["kill_switch"] = False
    store.risk["halt_reason"] = ""
    store.risk["auto_enabled"] = True
    store.risk.pop("halted_at", None)
    store.save()
    store.log_event("resume", {"reason": reason[:300]})


__all__ = ["emergency_halt", "resume"]
