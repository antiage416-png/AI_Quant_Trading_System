from __future__ import annotations

from ..config import ChatConfig
from .base import LLMClient, LLMError, ToolCall, ToolTurn, Usage

_cache: dict[str, LLMClient] = {}


def get_llm_client(cfg: ChatConfig) -> LLMClient:
    """설정의 제공자에 맞는 클라이언트(프로세스당 제공자·모델마다 하나)."""
    if cfg.provider == "anthropic":
        section = cfg.anthropic
    elif cfg.provider == "openai_compat":
        section = cfg.openai_compat
    else:
        raise ValueError(f"알 수 없는 LLM 제공자: {cfg.provider!r} (anthropic / openai_compat)")
    key = f"{cfg.provider}:{sorted(section.items())}"
    if key not in _cache:
        if cfg.provider == "anthropic":
            from .anthropic_client import AnthropicClient

            _cache[key] = AnthropicClient(section)
        else:
            from .openai_compat import OpenAICompatClient

            _cache[key] = OpenAICompatClient(section)
    return _cache[key]


__all__ = ["LLMClient", "LLMError", "ToolCall", "ToolTurn", "Usage", "get_llm_client"]
