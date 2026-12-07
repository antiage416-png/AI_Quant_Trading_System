# 출처: lumina-invest app/lib/llm_client.py @ 3459717 (VLLMClient·OpenAIClient 구조)
# 변경: 스트리밍(SSE)·네이티브 tool calls·메시지 형식 변환 추가. 키를 환경변수에서 호출 때만 읽음.
"""OpenAI 호환 구현 (vLLM·Ollama — 로컬 대안)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from .base import ChatViaTools, LLMError, OnText, ToolCall, ToolTurn, Usage

_STOP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        text = "\n".join(b["text"] for b in m["content"] if b["type"] == "text")
        if m["role"] == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)},
                }
                for b in m["content"]
                if b["type"] == "tool_use"
            ]
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        out += [
            {"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
            for b in m["content"]
            if b["type"] == "tool_result"
        ]
        if text:
            out.append({"role": "user", "content": text})
    return out


class OpenAICompatClient(ChatViaTools):
    def __init__(self, cfg: dict, http: httpx.Client | None = None):
        self.model = cfg["model"]
        self._embed_model = cfg.get("embed_model")
        self._base = cfg["base_url"].rstrip("/")
        self._http = http or httpx.Client(timeout=cfg.get("timeout_sec", 120))

    def _headers(self) -> dict:
        key = os.getenv("QCHAT_OPENAI_API_KEY", "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def embed(self, model, input_text):
        payload = {"model": model or self._embed_model, "input": input_text}
        try:
            r = self._http.post(f"{self._base}/embeddings", json=payload, headers=self._headers())
        except httpx.HTTPError as e:
            raise LLMError("connection", f"임베딩 서버 연결 실패: {e}") from e
        _raise_for_status(r)
        return [float(x) for x in r.json()["data"][0]["embedding"]]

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
        opts = options or {}
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": to_openai_messages(system, messages),
            "max_tokens": int(opts.get("max_tokens", 1000)),
            "temperature": float(opts.get("temperature", 0.2)),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
                }
                for t in tools
            ]
            payload["tool_choice"] = "auto" if allow_tools else "none"
        text: list[str] = []
        raw_calls: dict[int, dict] = {}
        finish, usage, done = None, Usage(), False
        try:
            url = f"{self._base}/chat/completions"
            with self._http.stream("POST", url, json=payload, headers=self._headers()) as r:
                if r.status_code >= 400:
                    r.read()
                    _raise_for_status(r)
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    ev = json.loads(data)
                    if ev.get("error"):
                        raise LLMError("server", f"LLM 서버 오류: {ev['error']}")
                    if ev.get("usage"):
                        usage = Usage(ev["usage"].get("prompt_tokens") or 0, ev["usage"].get("completion_tokens") or 0)
                    for choice in (ev.get("choices") or [])[:1]:
                        delta = choice.get("delta") or {}
                        finish = choice.get("finish_reason") or finish
                        if delta.get("content"):
                            text.append(delta["content"])
                            if on_text:
                                on_text(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            slot = raw_calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                            fn = tc.get("function") or {}
                            slot["id"] = slot["id"] or tc.get("id") or ""
                            slot["name"] = slot["name"] or fn.get("name") or ""
                            slot["args"] += fn.get("arguments") or ""
        except httpx.HTTPError as e:
            raise LLMError("connection", f"LLM 서버 연결 실패: {e}") from e
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            raise LLMError("format", f"LLM 응답을 해석하지 못했습니다: {e}") from e
        if finish is None and not done:
            raise LLMError("connection", "LLM 응답이 중간에 끊겼습니다.")
        calls = [_parse_call(i, c) for i, c in sorted(raw_calls.items())]
        stop = "tool_use" if calls and finish != "length" else _STOP.get(finish or "stop", finish)
        return ToolTurn("".join(text).strip(), calls, stop, usage)


def _parse_call(i: int, c: dict) -> ToolCall:
    call_id = c["id"] or f"call_{i}"
    if not c["name"]:
        return ToolCall(call_id, "unknown", {}, "도구 이름이 없습니다")
    try:
        args = json.loads(c["args"] or "{}")
    except json.JSONDecodeError:
        return ToolCall(call_id, c["name"], {}, "도구 인자가 올바른 JSON 이 아닙니다")
    if not isinstance(args, dict):
        return ToolCall(call_id, c["name"], {}, "도구 인자가 JSON 객체가 아닙니다")
    return ToolCall(call_id, c["name"], args)


def _raise_for_status(r: httpx.Response) -> None:
    if r.status_code < 400:
        return
    kind = {401: "auth", 403: "auth", 429: "rate_limit"}.get(
        r.status_code, "server" if r.status_code >= 500 else "bad_request"
    )
    raise LLMError(kind, f"LLM 서버 오류 {r.status_code}: {r.text[:300]}")
