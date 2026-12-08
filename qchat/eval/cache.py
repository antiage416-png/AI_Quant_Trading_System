"""평가용 LLM 응답 캐시 (data/eval_cache/). 같은 요청이면 다시 부르지 않는다(비용 절약)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path

from ..llm.base import ChatViaTools, LLMClient, ToolCall, ToolTurn, Usage


def _plain(x):
    """SDK 블록 객체를 JSON 으로. 저장한 블록은 다음 요청에 그대로 다시 쓸 수 있다."""
    if hasattr(x, "model_dump"):
        return _plain(x.model_dump(exclude_none=True))
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    return [_plain(v) for v in x] if isinstance(x, list | tuple) else x


class CachedLLM(ChatViaTools):
    def __init__(self, llm: LLMClient, cache_dir: Path):
        self._llm, self.dir, self.model = llm, Path(cache_dir), llm.model
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0
        self.saved_seconds = 0.0  # 캐시 덕에 건너뛴 시간. 지연을 잴 때 더해야 한다

    def embed(self, model, input_text):
        return self._llm.embed(model, input_text)

    def chat_with_tools(self, model, system, messages, tools, options=None, *, allow_tools=True, on_text=None):
        req = [model or self.model, system, _plain(messages), tools, options or {}, allow_tools]
        key = hashlib.sha256(json.dumps(req, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.dir / f"{key}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            self.hits += 1
            self.saved_seconds += d.get("seconds", 0.0)
            turn = ToolTurn(
                d["text"],
                [ToolCall(**c) for c in d["tool_calls"]],
                d["stop_reason"],
                Usage(**d["usage"]),
                d["content"],
            )
        else:
            t = time.monotonic()
            turn = self._llm.chat_with_tools(model, system, messages, tools, options, allow_tools=allow_tools)
            self.misses += 1
            d = dataclasses.asdict(dataclasses.replace(turn, content=None))
            d |= {"content": _plain(turn.content), "seconds": time.monotonic() - t}
            path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        if on_text and turn.text:
            on_text(turn.text)
        return turn
