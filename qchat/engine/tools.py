# 출처: domain-rag-lab app/services/tool_registry.py·tool_executor.py @ 85b2959 (등록·실행 구조)
# 변경: 신원 인자(session_id·domain)를 스키마에서 금지하고 서버 컨텍스트로 주입, 인자 검증, 출력 형식 고정.
"""도구 등록과 실행 (PRD §3.2, §3.3)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from qts.store.jsonschema_lite import check_schema, iter_errors

from ..llm.base import ToolCall
from ..masking import mask, mask_obj
from .context import BOTS, ServerContext, estimate_tokens, truncate_tokens

log = logging.getLogger(__name__)

IDENTITY_ARGS = {"userid", "sessionid", "conversationid", "bot", "domain", "accountmode"}
OUTPUT_KEYS = ("data", "summary", "source", "asof")


class ToolRegistrationError(ValueError):
    pass


class ToolInputError(ValueError):
    """도구가 '인자를 이렇게 바꿔 달라'고 모델에 알릴 때 던진다."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., dict]  # fn(ctx: ServerContext, **args) -> {"data","summary","source","asof"}
    bots: frozenset[str] = field(default_factory=lambda: frozenset(BOTS))


def _close_objects(schema: Any, path: str) -> Any:
    """신원 인자를 찾으면 예외. 모든 객체를 additionalProperties=false 로 닫아 정의 밖 인자를 막는다."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if "properties" in out or out.get("type") == "object":
        if out.get("additionalProperties") not in (None, False):
            raise ToolRegistrationError(f"{path}: additionalProperties 는 허용하지 않습니다")
        out["additionalProperties"] = False
        props = out.get("properties") or {}
        for name in props:
            if name.lower().replace("_", "").replace("-", "") in IDENTITY_ARGS:
                raise ToolRegistrationError(f"{path}.{name}: 신원 정보는 도구 인자가 될 수 없습니다(서버가 주입)")
        out["properties"] = {k: _close_objects(v, f"{path}.{k}") for k, v in props.items()}
    if "items" in out:
        out["items"] = _close_objects(out["items"], f"{path}[]")
    return out


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolRegistrationError(f"이미 등록된 도구: {tool.name}")
        if tool.input_schema.get("type") != "object":
            raise ToolRegistrationError(f"{tool.name}: 스키마 type 은 object 여야 합니다")
        unknown = set(tool.bots) - set(BOTS)
        if unknown:
            raise ToolRegistrationError(f"{tool.name}: 알 수 없는 봇 {sorted(unknown)}")
        check_schema(tool.input_schema)
        schema = _close_objects(tool.input_schema, tool.name)
        self._tools[tool.name] = Tool(tool.name, tool.description, schema, tool.fn, frozenset(tool.bots))

    def for_bot(self, bot: str) -> dict[str, Tool]:
        return {n: t for n, t in self._tools.items() if bot in t.bots}

    def definitions(self, bot: str) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self.for_bot(bot).values()
        ]


@dataclass
class ToolResult:
    ok: bool
    content: str  # 모델이 실제로 본 문자열(예산에 맞춰 잘림)
    output: dict


def _error(message: str, hint: str) -> dict:
    return {"error": mask(message), "hint": hint}


def execute(registry: ToolRegistry, ctx: ServerContext, call: ToolCall) -> dict:
    """도구 하나를 실행한다. 예외를 던지지 않고 {"error","hint"} 를 돌려준다."""
    tools = registry.for_bot(ctx.bot)
    if call.error:
        return _error(call.error, "도구 스키마에 맞는 JSON 객체로 다시 호출하세요.")
    tool = tools.get(call.name)
    if tool is None:
        return _error(f"없는 도구: {call.name}", f"쓸 수 있는 도구: {', '.join(tools) or '없음'}")
    errors = list(iter_errors(call.input, tool.input_schema))
    if errors:
        return _error("인자 오류: " + "; ".join(errors[:5]), "스키마의 형식과 범위에 맞게 다시 호출하세요.")
    try:
        out = tool.fn(ctx, **call.input)
        if not isinstance(out, dict) or set(out) != set(OUTPUT_KEYS):
            raise TypeError(f"도구 출력은 {OUTPUT_KEYS} 키를 가져야 합니다")
        return json.loads(json.dumps(mask_obj(out), ensure_ascii=False, allow_nan=False))
    except ToolInputError as e:
        return _error(str(e), "인자를 바꿔 다시 호출하세요.")
    except Exception as e:  # noqa: BLE001 — 도구 오류로 대화가 끊기지 않게 모델에 돌려준다
        log.warning("도구 %s 실패: %s: %s", call.name, type(e).__name__, mask(str(e)))
        return _error(f"{type(e).__name__}: {e}", "같은 호출을 반복하지 말고, 얻지 못한 정보는 없다고 답하세요.")


def fit_result(output: dict, room: int) -> ToolResult:
    """도구 출력을 남은 토큰 예산에 맞춘다. 잘랐으면 모델이 알 수 있게 표시한다."""
    ok = "error" not in output
    content = json.dumps(output, ensure_ascii=False)
    if estimate_tokens(content) <= room:
        return ToolResult(ok, content, output)
    if not ok:  # 오류는 짧게라도 전달한다
        short = _error(truncate_tokens(output["error"], 80), output["hint"])
        return ToolResult(False, json.dumps(short, ensure_ascii=False), output)
    head = {
        "truncated": True,
        "note": "결과가 길어 일부만 보입니다. 보이지 않는 값은 추측하지 마세요.",
        "summary": truncate_tokens(str(output["summary"]), 150),
        "asof": output["asof"],
        "source": output["source"],
    }
    left = room - estimate_tokens(json.dumps(head, ensure_ascii=False)) - 20
    if left < 30:
        over = _error("도구 결과 토큰 예산을 다 썼습니다", "지금까지 받은 결과로 답하세요.")
        return ToolResult(False, json.dumps(over, ensure_ascii=False), over)
    # JSON 안에 다시 넣으면 따옴표가 이스케이프돼 길어지므로, 실제 길이를 재며 줄인다
    preview = json.dumps(output["data"], ensure_ascii=False)
    while True:
        preview = truncate_tokens(preview, left)
        content = json.dumps(head | {"data_preview": preview}, ensure_ascii=False)
        if estimate_tokens(content) <= room or left < 30:
            return ToolResult(True, content, output)
        left = int(left * 0.9)
