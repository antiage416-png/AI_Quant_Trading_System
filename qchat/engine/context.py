"""서버 컨텍스트와 컨텍스트(토큰 예산) 조립기 (PRD §3.3, §3.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import Budget

BOTS = {"advisor": "trading", "finance": "finance"}  # 봇 → 도메인


@dataclass(frozen=True)
class ServerContext:
    """서버가 도구 실행기에 넣는 신원 정보. 모델이 정하지 못한다(도구 스키마에 없음)."""

    user_id: str
    session_id: str
    bot: str
    domain: str

    @classmethod
    def for_bot(cls, user_id: str, session_id: str, bot: str) -> ServerContext:
        if bot not in BOTS:
            raise ValueError(f"알 수 없는 봇: {bot!r} ({' / '.join(BOTS)})")
        return cls(user_id, session_id, bot, BOTS[bot])


@dataclass(frozen=True)
class Chunk:
    """RAG 청크 자리(B1에서 채운다)."""

    id: str
    title: str
    text: str
    section: str = ""
    as_of: str = ""


class QuestionError(ValueError):
    """질문이 없거나 너무 길다."""


def estimate_tokens(text: str) -> int:
    """토큰 수 어림값. 예산을 넘지 않도록 넉넉하게 센다(한글 1자 = 1토큰, ASCII 3자 = 1토큰)."""
    ascii_n = sum(1 for c in text if ord(c) < 128)
    return math.ceil(ascii_n / 3 + (len(text) - ascii_n))


def truncate_tokens(text: str, limit: int) -> str:
    if estimate_tokens(text) <= limit:
        return text
    used = 0.0
    for i, c in enumerate(text):
        used += 1 / 3 if ord(c) < 128 else 1
        if used > limit - 1:
            return text[:i] + "…"
    return text


def last_user_question(messages: list[dict]) -> tuple[str, list[dict]]:
    """(마지막 user 메시지, 그 앞 히스토리). lumina 는 첫 user 메시지를 뽑아 옛 질문에 답했다."""
    if not messages or messages[-1]["role"] != "user":
        raise QuestionError("마지막 메시지가 사용자 질문이 아닙니다")
    question = str(messages[-1]["content"]).strip()
    if not question:
        raise QuestionError("질문이 비어 있습니다")
    return question, messages[:-1]


def group_turns(history: list[dict]) -> list[list[dict]]:
    """user 로 시작하는 대화 턴으로 묶는다. user 없이 시작하는 앞부분은 버린다."""
    turns: list[list[dict]] = []
    for m in history:
        if m["role"] == "user":
            turns.append([m])
        elif turns:
            turns[-1].append(m)
    return turns


def render_question(question: str, chunks: list[Chunk], budget: Budget) -> str:
    if not chunks:
        return question
    lines = []
    for i, c in enumerate(chunks[: budget.max_chunks], 1):
        head = f"[{i}] {c.title}" + (f" > {c.section}" if c.section else "") + (f" ({c.as_of})" if c.as_of else "")
        lines.append(f"{head}\n{truncate_tokens(c.text, budget.chunk_tokens)}")
    return f"[질문]\n{question}\n\n[참고 문서]\n" + "\n\n".join(lines)


def assemble(system: str, messages: list[dict], chunks: list[Chunk], budget: Budget) -> tuple[str, list[dict]]:
    """(질문 원문, LLM 에 보낼 메시지). 넘치면 오래된 히스토리 턴부터 버린다."""
    question, history = last_user_question(messages)
    if estimate_tokens(question) > budget.question_tokens:
        raise QuestionError(f"질문이 너무 깁니다(약 {budget.question_tokens}토큰 이내로 줄여 주세요)")
    content = render_question(question, chunks, budget)
    fixed = estimate_tokens(system) + estimate_tokens(content) + budget.tool_result_tokens
    room = min(budget.history_tokens, budget.total_tokens - fixed)
    kept: list[list[dict]] = []
    for turn in reversed(group_turns(history)[-budget.history_turns :] if budget.history_turns else []):
        room -= sum(estimate_tokens(m["content"]) for m in turn)
        if room < 0:
            break
        kept.insert(0, turn)
    return question, [m for t in kept for m in t] + [{"role": "user", "content": content}]
