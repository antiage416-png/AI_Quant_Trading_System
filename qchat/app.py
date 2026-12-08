"""봇 조립: 설정 → LLM·도구·검색·출력 검사 → ChatService. CLI·화면·평가가 같이 쓴다."""

from __future__ import annotations

from collections.abc import Callable

import qts.config as qts_config

from .config import ChatConfig
from .engine import prompts
from .engine.agent import Agent
from .engine.citations import FinanceChecker, volatile_note
from .engine.context import Chunk
from .engine.doc_agent import DocAgent, FinanceAgentChecker, product_note
from .engine.numbers import AdvisorChecker
from .engine.route import choose_path, is_product_question
from .engine.service import ChatService
from .engine.tools import ToolRegistry
from .llm.base import LLMClient
from .products.collect import api_fetch, api_key, load_products_config
from .rag.retriever import Retriever
from .store import ChatStore
from .tools.advisor import build_registry as advisor_registry
from .tools.advisor.data import TradingData
from .tools.finance import build_registry as finance_registry

BOT_LABELS = {"advisor": "투자 비서", "finance": "금융 상담"}
ENABLED_BOTS = ["advisor", "finance"]


def finance_agent(llm: LLMClient, cfg: ChatConfig) -> Agent:
    """고정 RAG: 도구 없이 검색 1회 → 생성."""
    return Agent(llm, ToolRegistry(), cfg, FinanceChecker(), finisher=volatile_note)


def finance_doc_agent(llm: LLMClient, cfg: ChatConfig, searcher, get_fetch=None) -> DocAgent:
    """에이전트 경로: 모델이 도구로 문서를 찾고 계산한다.

    get_fetch 를 줘야 금융감독원 API 를 부른다 — 응답을 파일에 남기는 평가(CachedLLM)에서는 주지 않는다.
    """

    def get_chunks(ids: list[str], user_id: str) -> dict:
        rows = searcher.store.get_chunks(ids, user_id)
        return {
            i: Chunk(i, r["title"], r["body"], r["section_path"], r["as_of"], bool(r["volatile"]), r["n_tokens"])
            for i, r in rows.items()
        }

    return DocAgent(
        llm,
        finance_registry(lambda: searcher, cfg.data_dir / "products.db", get_fetch),
        cfg,
        FinanceAgentChecker(),
        system=f"{prompts.system('finance')}\n\n{prompts.system('finance_agent')}",
        finisher=lambda a, ev: volatile_note(a, ev) + product_note(ev),
        get_chunks=get_chunks,
    )


def finance_service(llm: LLMClient, cfg: ChatConfig, store: ChatStore, searcher) -> ChatService:
    """config/chat.json 의 finance.mode: fixed | agent | auto. fixed 여도 상품 금리·수익률 질문은 도구가 있는 agent 로 보낸다."""
    fixed = ("fixed", finance_agent(llm, cfg), Retriever(searcher))
    agent = ("agent", finance_doc_agent(llm, cfg, searcher, lambda: api_fetch(load_products_config())), None)
    if cfg.finance_mode == "agent":
        return ChatService(agent[1], store)
    if cfg.finance_mode == "auto":
        return ChatService(fixed[1], store, router=lambda q: agent if choose_path(q) == "agent" else fixed)
    if api_key() or (cfg.data_dir / "products.db").exists():
        return ChatService(fixed[1], store, router=lambda q: agent if is_product_question(q) else fixed)
    return ChatService(fixed[1], store, fixed[2])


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
