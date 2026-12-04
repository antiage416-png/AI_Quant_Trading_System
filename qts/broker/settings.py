"""주문 계층 설정 로드(config/orders.json). 코드에 값을 박지 않는다(CLAUDE.md)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

from ..config import CONFIG_DIR


def _hhmm(text: str) -> time:
    h, m = str(text).split(":")
    return time(int(h), int(m))


@dataclass(frozen=True)
class OrderConfig:
    buy_offset_ticks: int = 1
    sell_offset_ticks: int = 1
    max_requote_move_pct: float = 10.0
    soft_deadline_sec: float = 60.0
    pending_grace_sec: float = 30.0
    unknown_lost_min: float = 10.0
    match_window_before_sec: float = 60.0
    match_window_after_min: float = 10.0
    cancel_open_after_min: float = 30.0
    batch_limit: int = 100
    order_start: time = time(9, 0)
    order_deadline: time = time(9, 5)
    confirm_interval_sec: float = 120.0
    confirm_until: time = time(15, 30)
    report_at: time = time(15, 40)
    real_max_order_krw: float = 500_000.0
    real_max_daily_krw: float = 2_000_000.0
    real_confirm_phrase: str = "실전 계좌로 실제 주문을 냅니다"
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def load(cls, path: Path | None = None) -> OrderConfig:
        p = Path(path) if path else CONFIG_DIR / "orders.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        lim, conf, sch = raw.get("limit", {}), raw.get("confirm", {}), raw.get("schedule", {})
        real = raw.get("real_limits", {})
        d = cls()
        return cls(
            buy_offset_ticks=int(lim.get("buy_offset_ticks", d.buy_offset_ticks)),
            sell_offset_ticks=int(lim.get("sell_offset_ticks", d.sell_offset_ticks)),
            max_requote_move_pct=float(lim.get("max_requote_move_pct", d.max_requote_move_pct)),
            soft_deadline_sec=float(conf.get("soft_deadline_sec", d.soft_deadline_sec)),
            pending_grace_sec=float(conf.get("pending_grace_sec", d.pending_grace_sec)),
            unknown_lost_min=float(conf.get("unknown_lost_min", d.unknown_lost_min)),
            match_window_before_sec=float(conf.get("match_window_before_sec", d.match_window_before_sec)),
            match_window_after_min=float(conf.get("match_window_after_min", d.match_window_after_min)),
            cancel_open_after_min=float(conf.get("cancel_open_after_min", d.cancel_open_after_min)),
            batch_limit=int(conf.get("batch_limit", d.batch_limit)),
            order_start=_hhmm(sch.get("order_start", "09:00")),
            order_deadline=_hhmm(sch.get("order_deadline", "09:05")),
            confirm_interval_sec=float(sch.get("confirm_interval_sec", d.confirm_interval_sec)),
            confirm_until=_hhmm(sch.get("confirm_until", "15:30")),
            report_at=_hhmm(sch.get("report_at", "15:40")),
            real_max_order_krw=float(real.get("max_order_krw", d.real_max_order_krw)),
            real_max_daily_krw=float(real.get("max_daily_krw", d.real_max_daily_krw)),
            real_confirm_phrase=str(real.get("confirm_phrase", d.real_confirm_phrase)),
            raw=raw,
        )


__all__ = ["OrderConfig"]
