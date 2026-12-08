"""봇 조립: 설정 → LLM·도구·검색·출력 검사 → ChatService. CLI·화면·평가가 같이 쓴다."""

from __future__ import annotations

from .config import ChatConfig
from .engine.agent import Agent
from .engine.citations import FinanceChecker, volatile_note
from .engine.service import ChatService
from .engine.tools import ToolRegistry
from .llm.base import LLMClient
from .rag.retriever import Retriever
from .store import ChatStore


def finance_agent(llm: LLMClient, cfg: ChatConfig) -> Agent:
    """고정 RAG: 도구 없이 검색 1회 → 생성."""
    return Agent(llm, ToolRegistry(), cfg, FinanceChecker(), finisher=volatile_note)


def finance_service(llm: LLMClient, cfg: ChatConfig, store: ChatStore, searcher) -> ChatService:
    return ChatService(finance_agent(llm, cfg), store, Retriever(searcher))


BOT_LABELS = {"advisor": "투자 비서", "finance": "금융 상담"}
ENABLED_BOTS = ["finance"]  # advisor 는 B3 에서 켠다


def build_service(bot: str, llm: LLMClient, cfg: ChatConfig, store: ChatStore, searcher) -> ChatService:
    """searcher 는 함수(필요할 때만 검색 모델을 올린다)."""
    if bot == "finance":
        return finance_service(llm, cfg, store, searcher())
    raise ValueError(f"아직 쓸 수 없는 봇: {bot}")
