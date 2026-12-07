"""Claude API 구현 (Messages API 네이티브 tool use).

- temperature 는 보내지 않는다: API 버전 2026-10-21(SDK 2.x)은 모든 모델에서 400 으로 거부한다.
- thinking 토큰도 max_tokens 에 포함되고 Opus 5.5 는 thinking 을 끌 수 없다. 그래서 요청 max_tokens 는
  답변 한도(options.max_tokens) + thinking_headroom 이다.
- 도구를 막을 때 tools 를 빼지 않고 tool_choice=none 을 쓴다: tools 가 바뀌면 앞선 thinking 블록이 무효가 된다.
"""

from __future__ import annotations

from typing import Any

import anthropic

from .base import ChatViaTools, LLMError, OnText, ToolCall, ToolTurn, Usage


class AnthropicClient(ChatViaTools):
    def __init__(self, cfg: dict, client: Any = None):
        self.model = cfg["model"]
        self._effort = cfg.get("effort")
        self._headroom = int(cfg.get("thinking_headroom_tokens", 0))
        # 키는 SDK 가 환경(ANTHROPIC_API_KEY)에서 직접 읽는다 — 이 객체에 저장하지 않는다.
        self._client = client or anthropic.Anthropic(timeout=cfg.get("timeout_sec", 120))

    def embed(self, model, input_text):
        raise NotImplementedError("Claude API 에는 임베딩이 없습니다. 임베딩은 bge-m3(B1)를 씁니다.")

    def chat_with_tools(
        self,
        model,
        system,
        messages,
        tools,
        options=None,
        *,
        allow_tools: bool = True,
        on_text: OnText | None = None,
    ) -> ToolTurn:
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "max_tokens": int((options or {}).get("max_tokens", 1000)) + self._headroom,
            "messages": messages,
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = {"type": "auto" if allow_tools else "none"}
        if self._effort:
            kwargs["output_config"] = {"effort": self._effort}
        try:
            with self._client.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    if on_text:
                        on_text(text)
                msg = stream.get_final_message()
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMError("auth", "Claude API 인증 실패 — .env 의 ANTHROPIC_API_KEY 를 확인하세요.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", "Claude API 호출 한도 초과 — 잠시 뒤 다시 시도하세요.") from e
        except anthropic.APIStatusError as e:
            kind = "server" if e.status_code >= 500 else "bad_request"
            raise LLMError(kind, f"Claude API 오류 {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("connection", "Claude API 에 연결하지 못했습니다.") from e
        except anthropic.AnthropicError as e:
            raise LLMError("server", f"Claude API 오류: {e}") from e
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            raise LLMError("auth", "Claude API 키가 없습니다 — .env 에 ANTHROPIC_API_KEY 를 넣으세요.") from e
        except ValueError as e:
            raise LLMError("format", f"Claude 응답을 해석하지 못했습니다: {e}") from e
        return _to_turn(msg)


def _to_turn(msg: Any) -> ToolTurn:
    if msg.stop_reason == "refusal":
        raise LLMError("refusal", "모델이 안전 정책으로 답변을 거절했습니다.")
    text, calls = [], []
    for b in msg.content:
        if b.type == "text":
            text.append(b.text)
        elif b.type == "tool_use":
            ok = isinstance(b.input, dict)
            calls.append(
                ToolCall(b.id, b.name, b.input if ok else {}, None if ok else "도구 인자가 JSON 객체가 아닙니다")
            )
    u = msg.usage
    usage = Usage(
        u.input_tokens or 0,
        u.output_tokens or 0,
        u.cache_read_input_tokens or 0,
        u.cache_creation_input_tokens or 0,
    )
    return ToolTurn("".join(text).strip(), calls, msg.stop_reason or "end_turn", usage, msg.content)
