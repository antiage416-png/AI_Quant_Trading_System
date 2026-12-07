# 출처: lumina-invest app/lib/llm_client.py @ 3459717 (LLMClient 프로토콜 구조)
# 변경: 동기 호출, chat_with_tools(네이티브 tool use) 추가, 옵션 이름을 max_tokens·temperature 로 통일, 사용량·오류 타입 추가.
"""LLM 추상화 (PRD §3.1, 결정 C2·C3).

메시지는 Anthropic 형식을 공통 형식으로 쓴다: {"role": "user"|"assistant", "content": 문자열 또는 블록 목록}.
다른 제공자는 구현 안에서 변환한다. 텍스트에서 JSON 을 찾아 도구 호출로 해석하지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

OnText = Callable[[str], None]


class LLMError(RuntimeError):
    """LLM 호출 실패. kind: auth | rate_limit | bad_request | server | connection | refusal | format | empty."""

    def __init__(self, kind: str, message: str):
        from ..masking import mask

        super().__init__(mask(message))
        self.kind = kind


@dataclass
class Usage:
    input_tokens: int = 0  # 캐시를 쓰지 않은 입력
    output_tokens: int = 0  # thinking 포함
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens

    def cost_usd(self, price: dict | None) -> float | None:
        """단가표(백만 토큰당 달러)가 없는 모델은 None — 0원으로 기록하지 않는다."""
        if not price:
            return None
        total = (
            self.input_tokens * price["input"]
            + self.output_tokens * price["output"]
            + self.cache_read_tokens * price.get("cache_read", price["input"])
            + self.cache_write_tokens * price.get("cache_write", price["input"])
        )
        return round(total / 1_000_000, 8)


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict
    error: str | None = None  # 응답 형식 오류(인자가 JSON 객체가 아님 등). 있으면 실행하지 않고 모델에 알린다


@dataclass
class ToolTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"  # end_turn | tool_use | max_tokens | …
    usage: Usage = field(default_factory=Usage)
    # 다음 요청에 그대로 돌려줄 assistant content. Anthropic 은 thinking 블록을 고치지 않고 돌려줘야 한다.
    content: Any = None

    def assistant_content(self) -> Any:
        if self.content is not None:
            return self.content
        blocks: list[dict] = [{"type": "text", "text": self.text}] if self.text else []
        blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in self.tool_calls]
        return blocks


class LLMClient(Protocol):
    model: str

    def chat(self, model: str | None, messages: list[dict], options: dict | None = None, system: str = "") -> str: ...

    def embed(self, model: str | None, input_text: str) -> list[float]: ...

    def chat_with_tools(
        self,
        model: str | None,
        system: str,
        messages: list[dict],
        tools: list[dict],
        options: dict | None = None,
        *,
        allow_tools: bool = True,
        on_text: OnText | None = None,
    ) -> ToolTurn:
        """tools = [{"name","description","input_schema"}]. allow_tools=False 면 도구 정의는 보내되 호출은 막는다."""
        ...


class ChatViaTools:
    """chat() 을 chat_with_tools() 로 구현하는 믹스인."""

    def chat(self, model, messages, options=None, system="") -> str:
        return self.chat_with_tools(model, system, messages, [], options).text
