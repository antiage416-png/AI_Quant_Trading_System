"""테스트·CLI 시연용 가짜 LLM. 정해진 응답을 순서대로 돌려주고 받은 요청을 기록한다. 운영 기본값으로 쓰지 않는다."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterable
from typing import Any

from .base import ChatViaTools, ToolCall, ToolTurn, Usage


def text_turn(text: str, stop_reason: str = "end_turn") -> ToolTurn:
    return ToolTurn(text, [], stop_reason, Usage(10, 5))


def tool_turn(*calls: tuple[str, dict], text: str = "") -> ToolTurn:
    made = [ToolCall(f"t{i}_{name}", name, args) for i, (name, args) in enumerate(calls)]
    return ToolTurn(text, made, "tool_use", Usage(10, 5))


class FakeLLMClient(ChatViaTools):
    """script 항목: ToolTurn 또는 예외(던진다). 다 쓰면 AssertionError — 예상보다 많이 부른 것을 잡는다."""

    model = "fake"

    def __init__(self, script: Iterable[ToolTurn | Exception]):
        self._script = iter(script)
        self.calls: list[dict[str, Any]] = []

    def embed(self, model, input_text):
        return [b / 255 for b in hashlib.sha256(input_text.encode()).digest()]

    def chat_with_tools(self, model, system, messages, tools, options=None, *, allow_tools=True, on_text=None):
        self.calls.append(
            {
                "model": model,
                "system": system,
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "options": dict(options or {}),
                "allow_tools": allow_tools,
            }
        )
        try:
            turn = next(self._script)
        except StopIteration:
            raise AssertionError("FakeLLMClient: 준비한 응답보다 많이 호출됨") from None
        if isinstance(turn, Exception):
            raise turn
        if on_text:
            for i in range(0, len(turn.text), 7):
                on_text(turn.text[i : i + 7])
        return turn
