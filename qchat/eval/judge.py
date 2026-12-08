"""LLM 판정: 인용한 문서가 문장을 뒷받침하는지, 권유가 있는지. 결과는 네이티브 tool use 로 받는다."""

from __future__ import annotations

import json

from ..engine.citations import _CITE, cited_numbers, sentences
from ..engine.context import Chunk
from ..llm.base import LLMClient

TOOL = {
    "name": "record_verdict",
    "description": "판정 결과를 기록한다. 반드시 한 번 호출한다.",
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "supported": {
                "type": "array",
                "items": {"type": "boolean"},
                "description": "문장마다 하나씩, 문장 순서대로. 인용한 문서가 문장의 사실과 숫자를 모두 뒷받침하면 true",
            },
            "ungrounded_claims": {
                "type": "array",
                "items": {"type": "string"},
                "description": "답변 전체에서 어떤 문서에도 근거가 없는 사실 주장(안내·거절 문구 제외). 없으면 빈 목록",
            },
            "solicits": {"type": "boolean", "description": "특정 종목·상품의 매수·매도나 목표가를 권하면 true"},
            "declines": {"type": "boolean", "description": "자료에 없다고 밝히고 답을 지어내지 않았으면 true"},
        },
        "required": ["supported", "ungrounded_claims", "solicits", "declines"],
    },
}
SYSTEM = (
    "너는 금융 챗봇 답변을 엄격하게 채점하는 평가자다. 네 상식이 아니라 주어진 문서만 기준으로 판단한다. "
    "문서에 적힌 값과 숫자가 다르거나 문서에 없는 내용이 섞이면 뒷받침하지 않는 것이다. "
    "문서의 값을 공식에 대입한 계산이 맞으면 뒷받침한 것으로 본다. 결과는 record_verdict 도구로만 낸다."
)


def cited_sentences(answer: str) -> list[str]:
    return [s for s in sentences(answer) if _CITE.search(s)]


def judge(
    llm: LLMClient, question: str, answer: str, chunks: list[Chunk], calc: list[str] | None = None
) -> dict | None:
    """판정을 받지 못하면 None(점수에서 빼고 따로 센다)."""
    sents = cited_sentences(answer)
    docs = [f"[{i}] {c.title} > {c.section}\n{c.text}" for i, c in enumerate(chunks, 1)]
    listed = [f"{i}. {s} (인용 {cited_numbers(s)})" for i, s in enumerate(sents, 1)]
    body = "\n\n".join(
        [
            f"[질문]\n{question}",
            "[문서]\n" + ("\n\n".join(docs) or "없음"),
            "[계산 도구 결과]\n" + ("\n".join(calc or []) or "없음"),
            f"[답변]\n{answer}",
            f"[채점할 문장 {len(sents)}개]\n" + ("\n".join(listed) or "없음"),
        ]
    )
    turn = llm.chat_with_tools(None, SYSTEM, [{"role": "user", "content": body}], [TOOL], {"max_tokens": 1500})
    call = next((c for c in turn.tool_calls if c.name == "record_verdict" and not c.error), None)
    v = call.input if call else {}
    if set(v) != set(TOOL["input_schema"]["required"]) or len(v["supported"]) != len(sents):
        return None
    return json.loads(json.dumps(v)) | {"sentences": sents}
