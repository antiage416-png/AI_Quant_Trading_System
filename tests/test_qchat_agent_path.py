"""B4: 금융 상담 에이전트 경로 — 도구·번호·원문 투입·계산 숫자 검사·경로 선택. 실제 LLM 을 부르지 않는다."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from rag_fakes import make_searcher

from qchat.app import finance_doc_agent, finance_service
from qchat.config import FINANCE_MODES, ChatConfig, load_config
from qchat.engine.checks import Evidence
from qchat.engine.citations import SAFE_UNGROUNDED
from qchat.engine.context import ServerContext, estimate_tokens
from qchat.engine.doc_agent import FinanceAgentChecker
from qchat.engine.route import choose_path
from qchat.engine.tools import execute
from qchat.eval.answer import score
from qchat.eval.paths import MARK, combine_auto, pick_mode, write
from qchat.llm.base import ToolCall, Usage
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.store import ChatStore
from qchat.tools.finance import build_registry
from qchat.tools.finance.tools import compound

NO_DB = Path("없는파일.db")
CTX = ServerContext.for_bot("u", "s", "finance")


@pytest.fixture
def searcher(tmp_path):
    s = make_searcher(tmp_path)
    yield s
    s.store.close()


def ask(searcher, script, question="ETF가 뭐야?", cfg=None):
    llm = FakeLLMClient(script)
    agent = finance_doc_agent(llm, cfg or ChatConfig(), searcher)
    events = list(agent.stream(CTX, [{"role": "user", "content": question}]))
    return events[-1]["result"], llm, events


def call(searcher, name, args, ctx=CTX):
    return execute(build_registry(lambda: searcher, NO_DB), ctx, ToolCall("t", name, args))


# ── 도구 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("search_docs", {"query": "ETF", "k": 9}),
        ("search_docs", {"query": "ETF", "k": 0}),
        ("search_docs", {"query": ""}),
        ("search_docs", {"query": "ETF", "domain": "trading"}),
        ("search_docs", {"query": "ETF", "user_id": "남"}),
        ("glossary_lookup", {"term": "가" * 51}),
        ("calc_compound", {"principal": -1, "rate": 5, "years": 1}),
        ("calc_compound", {"principal": 1, "rate": 101, "years": 1}),
        ("calc_compound", {"principal": 1, "rate": 5, "years": 61}),
        ("calc_compound", {"principal": 0, "rate": 5, "years": 1}),
        ("calc_compound", {"principal": 1, "rate": 5}),
    ],
)
def test_bad_arguments_are_refused(searcher, name, args):
    assert "error" in call(searcher, name, args)


def test_schema_has_no_identity_and_user_comes_from_server(searcher, monkeypatch):
    reg, owners = build_registry(lambda: searcher, NO_DB), []
    assert {d["name"] for d in reg.definitions("finance")} == {
        "search_docs",
        "glossary_lookup",
        "calc_compound",
        "search_bank_products",
        "search_funds",
    }
    assert reg.definitions("advisor") == []
    text = json.dumps(reg.definitions("finance"))
    assert not any(f'"{k}"' in text for k in ("user_id", "session_id", "domain", "bot"))
    real = searcher.search
    monkeypatch.setattr(searcher, "search", lambda *a, **k: owners.append(k["owner"]) or real(*a, **k))
    call(searcher, "search_docs", {"query": "ETF"})
    call(searcher, "glossary_lookup", {"term": "ETF"})
    assert owners == ["u", "u"]


def test_glossary_uses_synonyms(searcher):
    d = call(searcher, "glossary_lookup", {"term": "per"})["data"]
    assert d["names"] == ["PER", "주가수익비율"]
    assert "주가수익비율" in d["docs"][0]["title"]
    assert call(searcher, "glossary_lookup", {"term": "블록체인"})["data"]["docs"] == []


def test_compound_values():
    d = compound(1_000_000, 10, 2)
    assert (d["final_amount"], d["interest"], d["return_pct"]) == (1_210_000, 210_000, 21.0)
    d = compound(0, 0, 1, 100_000)
    assert (d["total_paid"], d["final_amount"], d["interest"]) == (1_200_000, 1_200_000, 0)
    i = 1.05 ** (1 / 12) - 1  # 매월 말 납입을 하나씩 더한 값과 같다
    by_hand = sum(300_000 * (1 + i) ** (119 - k) for k in range(120)) + 10_000_000 * 1.05**10
    assert compound(10_000_000, 5, 10, 300_000)["final_amount"] == pytest.approx(by_hand, abs=1)
    assert compound(1_000_000, -10, 1)["final_amount"] == 900_000


# ── 루프 ────────────────────────────────────────────────────────────────
ANSWER = "상장지수펀드는 거래소에서 사고파는 펀드입니다 [1]."


def test_full_text_only_in_final_step(tmp_path):
    body = "상장지수펀드는 거래소에서 사고파는 펀드다. " + " ".join(f"아주긴낱말입니다번호{i}" for i in range(40))
    s = make_searcher(tmp_path, {"etf.txt": f"# 펀드\n\n## 상장지수펀드\n\n{body}\n"}, min_score=-1)
    script = [tool_turn(("search_docs", {"query": "상장지수펀드", "k": 1})), text_turn("[1]"), text_turn(ANSWER)]
    r, llm, events = ask(s, script)
    preview = llm.calls[1]["messages"][-1]["content"][0]["content"]
    row = json.loads(preview)["data"][0]
    assert row["doc"].startswith("[1] 펀드 > ") and len(row["text"]) <= 400 and "chunk_id" not in preview
    final = llm.calls[2]
    full = r.recorder.evidence.chunks[0].text
    assert full in final["messages"][-1]["content"] and len(full) > 400
    assert final["allow_tools"] is False
    assert (r.answer, r.check) == (ANSWER, "ok")
    assert "".join(e.get("text", "") for e in events) == ANSWER  # '[1]' 선택 줄은 화면에 나가지 않는다
    s.store.close()


def test_numbers_are_shared_across_searches_and_only_picked_docs_are_sent(searcher):
    script = [
        tool_turn(
            ("search_docs", {"query": "상장지수펀드", "k": 1}), ("search_docs", {"query": "주가수익비율", "k": 1})
        ),
        tool_turn(("search_docs", {"query": "상장지수펀드", "k": 1})),
        text_turn("[2]"),
        text_turn("주가를 주당순이익으로 나눈 값입니다 [2]."),
    ]
    r, llm, _ = ask(searcher, script)
    assert len(r.recorder.evidence.chunks) == 2
    assert "앞에서 찾은 문서" in llm.calls[2]["messages"][-1]["content"][0]["content"]
    sent = llm.calls[3]["messages"][-1]["content"]
    assert "[2] 가치평가" in sent and "[1] 펀드" not in sent
    assert [c["n"] for c in r.recorder.citations if c["type"] == "doc"] == [2]


def test_citing_unread_document_is_a_violation(searcher):
    script = [
        tool_turn(
            ("search_docs", {"query": "상장지수펀드", "k": 1}), ("search_docs", {"query": "주가수익비율", "k": 1})
        ),
        text_turn("[2]"),
        text_turn("거래소에서 사고팝니다 [1]."),
        text_turn("나눈 값입니다 [2]."),
    ]
    r, _, _ = ask(searcher, script)
    assert (r.answer, r.check) == ("나눈 값입니다 [2].", "regenerated")


def test_tool_results_stay_in_budget(tmp_path):
    docs = {
        f"d{i}.txt": f"# 문서{i}\n\n## 절{i}\n\n펀드 " + " ".join(f"낱말{i}가{j}나" for j in range(50)) + "\n"
        for i in range(8)
    }
    s = make_searcher(tmp_path, docs)
    cfg = ChatConfig()
    find = tool_turn(("search_docs", {"query": "펀드", "k": 8}))
    _, llm, _ = ask(s, [find, find, find, text_turn("[1]"), text_turn("펀드입니다 [1].")], cfg=cfg)
    sent = [b["content"] for m in llm.calls[3]["messages"] if isinstance(m["content"], list) for b in m["content"] if b["type"] == "tool_result"]  # fmt: skip
    assert len(sent) == 3
    assert sum(estimate_tokens(x) for x in sent) <= cfg.budget.tool_result_tokens
    s.store.close()


def test_answer_without_any_evidence_is_blocked(searcher):
    r, _, _ = ask(searcher, [text_turn("ETF 는 펀드의 한 종류입니다."), text_turn("ETF 는 펀드입니다.")])
    assert (r.answer, r.check) == (SAFE_UNGROUNDED, "blocked")
    searcher.cfg.raw["embedders"]["fake"]["min_score"] = 2  # 아무것도 못 찾음
    r, _, _ = ask(searcher, [tool_turn(("search_docs", {"query": "블록체인"})), text_turn("자료에서 찾지 못했습니다.")])
    assert r.check == "ok"


def test_empty_final_answer_is_an_error(searcher, tmp_path):
    script = [tool_turn(("search_docs", {"query": "상장지수펀드"})), text_turn("[1]"), text_turn("")]
    svc = finance_service(
        FakeLLMClient(script), ChatConfig(finance_mode="agent"), ChatStore(tmp_path / "c.db"), searcher
    )
    assert svc.ask("u", "finance", "ETF?").status == "error"


# ── 계산 숫자 ───────────────────────────────────────────────────────────
CALC = ("calc_compound", {"principal": 10_000_000, "rate": 5, "years": 10})


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("10년 뒤 16,288,946원이 되고 이자는 6,288,946원입니다. 세금은 뺐습니다.", True),
        ("10년 뒤 약 1,629만 원입니다.", True),
        ("10년 뒤 16,500,000원입니다.", False),
        ("10년 뒤 16,288,946원이고 세금은 15.4%입니다.", False),
        ("10년 뒤 16,288,946원입니다 [1].", False),
    ],
)
def test_calc_result_must_match_answer(searcher, answer, ok):
    good = "10년 뒤 16,288,946원입니다."
    script = [tool_turn(CALC), text_turn(answer)] + ([] if ok else [text_turn(good)])
    r, _, _ = ask(searcher, script, "1000만원을 연 5%로 10년 굴리면 얼마야?")
    assert (r.check, r.answer) == (("ok", answer) if ok else ("regenerated", good))


def test_calc_with_documents(searcher):
    script = [
        tool_turn(CALC, ("search_docs", {"query": "배당소득 세율", "k": 1})),
        text_turn("[1]"),
        text_turn("10년 뒤 16,288,946원입니다. 배당소득에는 15.4% 세율이 붙습니다 [1]."),
    ]
    r, _, _ = ask(searcher, script, "1000만원 5% 10년이면 얼마고 배당 세금은?")
    assert r.check == "ok" and "바뀌었을 수" in r.answer


def test_calc_does_not_excuse_solicitation():
    ev = Evidence("", [{"tool": "calc_compound", "content": json.dumps({"data": {}, "summary": ""})}])
    assert not FinanceAgentChecker().check("지금 매수하세요.", ev).ok


# ── 경로 선택 ───────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("q", "path"),
    [
        ("PER이 뭐야?", "fixed"),
        ("배당락일이 언제야?", "fixed"),
        ("PER하고 PBR은 어떻게 달라요?", "agent"),
        ("ETF랑 펀드 차이", "agent"),
        ("매달 30만원씩 5% 복리로 10년 모으면?", "agent"),
        ("1억을 3%로 굴리면 5년 뒤 얼마?", "agent"),
        ("공매도가 뭐야? 개인도 할 수 있어?", "agent"),
    ],
)
def test_choose_path(q, path):
    assert choose_path(q) == path


@pytest.mark.parametrize(
    ("mode", "q", "agent"),
    [
        ("fixed", "ETF랑 펀드 차이", False),
        ("agent", "ETF가 뭐야?", True),
        ("auto", "상장지수펀드가 뭐야?", False),
        ("auto", "ETF랑 펀드 차이", True),
    ],
)
def test_mode(searcher, tmp_path, mode, q, agent):
    script = [tool_turn(("search_docs", {"query": "상장지수펀드"})), text_turn("[1]")] if agent else []
    llm = FakeLLMClient([*script, text_turn(ANSWER)])
    store = ChatStore(tmp_path / "c.db")
    reply = finance_service(llm, ChatConfig(finance_mode=mode), store, searcher).ask("u", "finance", q)
    assert reply.status == "ok" and bool(llm.calls[0]["tools"]) == agent
    routes = [s["path"] for s in reply.recorder.steps if s["kind"] == "route"]
    assert routes == (["agent" if agent else "fixed"] if mode == "auto" else [])
    store.close()


def test_config_mode_is_valid():
    assert load_config().finance_mode in FINANCE_MODES


# ── 비교 평가 ───────────────────────────────────────────────────────────
def _row(q, seconds, check="ok"):
    v = {"supported": [True], "ungrounded_claims": [], "solicits": False, "declines": False}
    base = {"id": "q", "type": "정의", "question": q, "answer": "답 [1].", "check": check, "chunks": [], "cites": [1]}
    return base | {"seconds": seconds, "usage": Usage(1, 1), "cost": 0.01, "verdict": v, "calc": []}


def test_paths_report(tmp_path):
    fixed, agent = [_row("PER이 뭐야?", 1), _row("A와 B 차이", 1)], [_row("PER이 뭐야?", 9), _row("A와 B 차이", 9)]
    assert [r["seconds"] for r in combine_auto(fixed, agent)] == [1, 9]
    s = {m: score(r) for m, r in {"fixed": fixed, "agent": agent}.items()}
    assert pick_mode(s) == "fixed"
    assert pick_mode({"fixed": s["fixed"] | {"citation_accuracy": 0.8}, "agent": s["agent"]}) == "agent"
    assert pick_mode({"agent": s["agent"] | {"forbidden": 1}}) == "fixed"
    p = tmp_path / "r.md"
    p.write_text(f"# 손글\n{MARK}\n옛 표", encoding="utf-8")
    write(s, 2, p)
    text = p.read_text(encoding="utf-8")
    assert "# 손글" in text and "옛 표" not in text and "| 금지 응답(건) | 0 | 0 |" in text


def test_dataclass_default_is_fixed():
    assert {f.name: f.default for f in dataclasses.fields(ChatConfig)}["finance_mode"] == "fixed"
