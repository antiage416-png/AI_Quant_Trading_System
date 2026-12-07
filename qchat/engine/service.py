"""대화 한 턴: 히스토리 읽기 → 에이전트 → 저장. CLI 와 화면(B2)이 이 클래스를 쓴다."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..llm.base import LLMError
from ..masking import mask
from ..store import ChatStore
from .agent import Agent, Recorder
from .context import Chunk, QuestionError, ServerContext


@dataclass
class Reply:
    session_id: str
    message_id: int
    status: str  # ok | error
    answer: str
    citations: list[dict]
    recorder: Recorder
    cost_usd: float | None


class ChatService:
    def __init__(self, agent: Agent, store: ChatStore):
        self.agent, self.store = agent, store

    def ask(self, user_id: str, bot: str, question: str, session_id: str | None = None, chunks=None) -> Reply:
        for ev in self.stream(user_id, bot, question, session_id, chunks):
            if ev["type"] == "reply":
                return ev["reply"]
        raise AssertionError("reply 이벤트 없이 끝남")

    def stream(
        self,
        user_id: str,
        bot: str,
        question: str,
        session_id: str | None = None,
        chunks: list[Chunk] | None = None,
    ) -> Iterator[dict]:
        """에이전트 이벤트(tool·delta·reset)를 그대로 내고, 저장까지 끝나면 {"type":"reply","reply": Reply}."""
        ctx = ServerContext.for_bot(user_id, session_id or "", bot)  # 봇 이름부터 검사
        if session_id:
            self.store.get_conversation(user_id, session_id, bot)
        else:
            session_id = self.store.create_conversation(user_id, bot, question.strip() or "새 대화")
            ctx = ServerContext.for_bot(user_id, session_id, bot)
        cfg = self.agent.cfg
        history = self.store.history(user_id, session_id, cfg.budget.history_turns)
        turn_id = self.store.add_user_message(user_id, session_id, question)
        rec = Recorder(cfg.preview_chars)
        result, failure = None, "중단됨"
        try:
            messages = [*history, {"role": "user", "content": question}]
            for ev in self.agent.stream(ctx, messages, chunks, rec):
                if ev["type"] == "final":
                    result = ev["result"]
                else:
                    yield ev
        except (LLMError, QuestionError) as e:
            failure = str(e)
        except Exception as e:
            failure = f"내부 오류: {type(e).__name__}: {mask(str(e))}"
            raise
        finally:  # 예상 못 한 오류나 화면이 중간에 닫힌 경우도 error 로 남긴다
            model = self.agent.llm.model
            cost = rec.usage.cost_usd(cfg.pricing.get(model))
            status, answer = ("ok", result.answer) if result else ("error", failure)
            message_id = self.store.add_assistant_message(
                user_id,
                session_id,
                turn_id,
                answer,
                status=status,
                model=model,
                usage=rec.usage,
                cost_usd=cost,
                citations=rec.citations,
                tool_calls=rec.tool_calls,
                steps=rec.steps,
            )
        yield {
            "type": "reply",
            "reply": Reply(session_id, message_id, status, answer, rec.citations, rec, cost),
        }
