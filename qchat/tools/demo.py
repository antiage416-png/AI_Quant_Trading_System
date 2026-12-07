"""B0 동작 확인용 가짜 도구 2개. B2·B3 에서 실제 도구로 바꾼다."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from ..engine.context import ServerContext
from ..engine.tools import Tool, ToolRegistry


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def echo_time(ctx: ServerContext) -> dict:
    now = _now()
    return {"data": {"now": now}, "summary": f"현재 한국 시각은 {now} 입니다.", "source": {"tool": "echo_time"}, "asof": now}  # fmt: skip


def add_numbers(ctx: ServerContext, numbers: list[float]) -> dict:
    total = sum(numbers)
    return {
        "data": {"numbers": numbers, "sum": total},
        "summary": f"합계는 {total} 입니다.",
        "source": {"tool": "add_numbers"},
        "asof": _now(),
    }


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    empty = {"type": "object", "properties": {}}
    reg.register(Tool("echo_time", "현재 한국 시각을 돌려준다. 지금 시각을 물을 때 쓴다.", empty, echo_time))
    numbers = {
        "type": "array",
        "items": {"type": "number", "minimum": -1e15, "maximum": 1e15},
        "minItems": 1,
        "maxItems": 20,
        "description": "더할 숫자(1~20개)",
    }
    schema = {"type": "object", "properties": {"numbers": numbers}, "required": ["numbers"]}
    reg.register(Tool("add_numbers", "숫자들의 합을 계산한다. 덧셈이 필요할 때 쓴다.", schema, add_numbers))
    return reg
