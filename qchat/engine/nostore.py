"""저장하면 안 되는 자료(금융감독원 오픈API 이용약관 제9조 3항)를 쓴 답변을 기록에서 뺀다.

화면에는 그대로 보여 주고 data/chat.db 에는 도구 이름·인자·기준일·출처만 남긴다.
"""

from __future__ import annotations

from .agent import Recorder

TOOLS = frozenset({"search_bank_products"})
HIDDEN = "(저장하지 않음)"
PLACEHOLDER = "(실시간으로 조회한 금리 답변은 저장하지 않습니다. 다시 보려면 같은 질문을 해 주세요.)"
_KEEP = {"n", "kind", "latency_ms", "name", "args", "ok", "path", "stop_reason", "tool_calls", "usage", "messages"}


def used(rec: Recorder) -> bool:
    return any(c["name"] in TOOLS for c in rec.tool_calls)


def scrubbed(rec: Recorder) -> dict:
    """저장할 citations·tool_calls·steps. 남길 것만 고르므로 새 항목이 생겨도 새지 않는다."""
    return {
        "citations": [c | {"output": {}} if c["type"] == "tool" else c for c in rec.citations],
        "tool_calls": [c | {"result_preview": HIDDEN} for c in rec.tool_calls],
        "steps": [{k: v for k, v in s.items() if k in _KEEP} for s in rec.steps],
    }
