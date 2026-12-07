"""실전 주문 문지기. OrderManager 가 environment=real 일 때 주문 PENDING 을 만들기 **전에** 부른다.

begin()        사이클 시작: 활성화 확인 + preflight. 실패 사유를 돌려주고, 통과한 사이클에서만 주문을 허용한다.
check_order()  주문마다: 활성화·비상정지를 DB 에서 다시 읽고(다른 터미널의 disable·kill 반영) 한도를 본다.
"""

from __future__ import annotations

from pathlib import Path

from . import activation
from .limits import check_order, load_limits, sync_limits
from .preflight import ntp_offset, run_preflight


class LiveGuard:
    def __init__(self, settings, store, *, config_path: Path | None = None, clock_offset=ntp_offset, **preflight_kw):
        self.settings = settings
        self.store = store
        self.config_path = config_path
        self.clock_offset = clock_offset
        self.preflight_kw = preflight_kw
        self._ready = False

    def begin(self, now=None) -> list[str]:
        self._ready = False
        try:
            self.store.refresh_risk()
            if why := activation.inactive_reason(self.settings, self.store):
                return [why]
            checks = run_preflight(
                self.settings,
                self.store,
                environment="real",
                now=now,
                config_path=self.config_path,
                clock_offset=self.clock_offset,
                **self.preflight_kw,
            )
        except Exception as exc:  # noqa: BLE001 - 확인할 수 없으면 주문하지 않는다
            return [f"실전 점검 오류: {exc}"]
        failed = [f"{c.name}: {c.detail}" for c in checks if not c.ok]
        self._ready = not failed
        return failed

    def check_order(self, book, *, symbol: str, side: str, amount: float, day: str) -> tuple[str, str] | None:
        if not self._ready:
            return "live_preflight", "사전 점검(preflight)을 통과하지 않은 주문"
        try:
            self.store.refresh_risk()
            if self.store.risk.get("kill_switch") or self.store.risk.get("auto_enabled") is False:
                return "halted", "비상정지 상태"
            if why := activation.inactive_reason(self.settings, self.store):
                return "live_inactive", why
            limits = load_limits(self.config_path)
            sync_limits(self.store, limits)
            return check_order(book, limits, symbol=symbol, side=side, amount=amount, day=day)
        except Exception as exc:  # noqa: BLE001
            return "live_guard_error", f"실전 안전 점검 오류 — 주문 안 함: {exc}"
