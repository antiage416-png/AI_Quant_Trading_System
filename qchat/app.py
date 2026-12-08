"""봇 조립: 설정 → LLM·도구·검색·출력 검사 → ChatService. CLI·화면·평가가 같이 쓴다."""

from __future__ import annotations

from collections.abc import Callable

import qts.config as qts_config

from .config import ChatConfig
from .engine.agent import Agent
from .engine.citations import FinanceChecker, volatile_note
from .engine.numbers import AdvisorChecker
from .engine.service import ChatService
from .engine.tools import ToolRegistry
from .llm.base import LLMClient
from .rag.retriever import Retriever
from .store import ChatStore
from .tools.advisor import build_registry as advisor_registry
from .tools.advisor.data import TradingData

BOT_LABELS = {"advisor": "투자 비서", "finance": "금융 상담"}
ENABLED_BOTS = ["advisor", "finance"]


def finance_agent(llm: LLMClient, cfg: ChatConfig) -> Agent:
    """고정 RAG: 도구 없이 검색 1회 → 생성."""
    return Agent(llm, ToolRegistry(), cfg, FinanceChecker(), finisher=volatile_note)


def finance_service(llm: LLMClient, cfg: ChatConfig, store: ChatStore, searcher) -> ChatService:
    return ChatService(finance_agent(llm, cfg), store, Retriever(searcher))


def trading_data(cfg: ChatConfig) -> TradingData:
    s = qts_config.Settings.from_env()
    return TradingData(cfg.data_dir / s.db_path.name, sector_cap_pct=s.risk_sector_cap_pct or None)


def advisor_agent(llm: LLMClient, cfg: ChatConfig, td: TradingData, get_searcher: Callable) -> Agent:
    return Agent(llm, advisor_registry(td, get_searcher), cfg, AdvisorChecker())


def build_service(bot: str, llm: LLMClient, cfg: ChatConfig, store: ChatStore, get_searcher: Callable) -> ChatService:
    """get_searcher 는 함수다 — 문서를 찾을 때만 검색 모델을 올린다."""
    if bot == "finance":
        return finance_service(llm, cfg, store, get_searcher())
    if bot == "advisor":
        return ChatService(advisor_agent(llm, cfg, trading_data(cfg), get_searcher), store)
    raise ValueError(f"알 수 없는 봇: {bot!r}")
