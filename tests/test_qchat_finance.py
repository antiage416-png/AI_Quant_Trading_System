"""B2: 고정 RAG — 인용 검사·부기·자료 없음·출력 검사·평가·화면. 실제 LLM 을 부르지 않는다."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rag_fakes import make_searcher

from qchat.app import finance_agent, finance_service
from qchat.config import ChatConfig
from qchat.engine import prompts
from qchat.engine.checks import SAFE_ANSWER, Evidence, find_solicitation
from qchat.engine.citations import (
    SAFE_UNGROUNDED,
    FinanceChecker,
    cited_numbers,
    numbers_in,
    uncited_number_sentences,
    volatile_note,
)
from qchat.engine.context import NO_DOCS, Chunk, ServerContext
from qchat.eval.answer import invented_numbers, score, write_report
from qchat.eval.cache import CachedLLM
from qchat.eval.judge import judge
from qchat.llm.base import Usage
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.rag.retriever import Retriever
from qchat.store import ChatStore

CTX = ServerContext.for_bot("u", "s", "finance")
DOCS = [
    Chunk("c1", "가치평가", "PER 은 주가를 주당순이익으로 나눈 값이다. 예: 15배", "PER", "unknown"),
    Chunk("c2", "세금", "배당소득세는 15.4% 다.", "배당", "2024-12-31", volatile=True),
]


def ask(script, question="PER이 뭐야?", chunks=DOCS):
    llm = FakeLLMClient(script)
    events = list(finance_agent(llm, ChatConfig()).stream(CTX, [{"role": "user", "content": question}], chunks))
    return events[-1]["result"], llm, events


# ── 인용 파싱 ───────────────────────────────────────────────────────────
def test_cited_numbers():
    assert cited_numbers("가 [2]. 나 [1][2], 다 [3, 4].") == [2, 1, 3, 4]


@pytest.mark.parametrize(
    "text",
    [
        "배당소득세는 15.4%입니다 [2].",
        "배당소득세는 15.4%입니다. [2]",
        "1. PER 은 주가를 이익으로 나눈 값입니다.",  # 목록 번호
        "코스피 200 과 S&P 500 은 지수입니다.",  # 이름
        "M2 는 통화 지표이고 결제는 T+2 입니다.",
        "| 항목 | 값 |\n|---|---|\n| 세율 | 15.4% [2] |",
        "| 항목 | 값 |\n|---|---|\n| 세율 | 15.4% |\n\n위 값은 세금 문서에 있습니다 [2].",
        "차이는 3가지입니다.",
    ],
)
def test_numbers_with_citation_pass(text):
    assert uncited_number_sentences(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "PER 은 좋은 지표입니다 [1]. 배당소득세는 15.4%입니다.",
        "- 한도는 2,000만 원",
        "| 항목 | 값 |\n|---|---|\n| 세율 | 15.4% |\n\n설명입니다.",
    ],
)
def test_numbers_without_citation_are_found(text):
    assert len(uncited_number_sentences(text)) == 1


def test_question_numbers_are_allowed():
    assert uncited_number_sentences("5,000만 원을 받으셨군요.", "5000만원 받으면?") == []
    assert numbers_in("2,000만 원과 15.4%") == {"2000", "15.4"}


# ── 출력 검사 흐름 ──────────────────────────────────────────────────────
GOOD = "PER 은 주가를 주당순이익으로 나눈 값입니다 [1]."


@pytest.mark.parametrize(
    ("bad", "why", "safe"),
    [
        ("PER 은 이익 배수입니다 [7].", "없는 인용 번호", SAFE_UNGROUNDED),
        ("PER 은 이익 배수입니다 [1]. 보통 10배가 기준입니다.", "인용 번호 없이 숫자", SAFE_UNGROUNDED),
        ("PER 은 이익 배수입니다.", "인용 번호가 하나도 없음", SAFE_UNGROUNDED),
        ("PER 이 낮으니 지금 매수하세요 [1].", "권유", SAFE_ANSWER),
    ],
)
def test_violation_regenerates_then_safe_answer(bad, why, safe):
    r, llm, events = ask([text_turn(bad), text_turn(GOOD)])
    assert (r.answer, r.check) == (GOOD, "regenerated")
    assert why in llm.calls[1]["messages"][-1]["content"]
    assert {"type": "reset"} in events
    r, _, events = ask([text_turn(bad), text_turn(bad)])
    assert (r.answer, r.check) == (safe, "blocked")
    assert r.recorder.citations == []
    shown = ""
    for e in events:  # 화면에 남는 글도 안전 문구뿐이다
        shown = "" if e["type"] == "reset" else shown + e.get("text", "")
    assert shown == safe


def test_good_answer_lists_only_cited_documents():
    r, llm, _ = ask([text_turn(GOOD)])
    assert r.check == "ok" and len(llm.calls) == 1
    assert [(c["n"], c["id"], c["asof"]) for c in r.recorder.citations] == [(1, "c1", "")]


def test_prompt_has_document_header_with_date():
    _, llm, _ = ask([text_turn(GOOD)])
    sent = llm.calls[0]["messages"][-1]["content"]
    assert "[1] 가치평가 > PER (기준일 미상)\nPER 은" in sent and "[2] 세금 > 배당 (기준일 2024-12-31)" in sent
    assert llm.calls[0]["system"] == prompts.system("finance") and llm.calls[0]["tools"] == []


def test_measured_chunk_is_not_cut():
    long = Chunk("c", "문서", "가" * 900, n_tokens=500)
    _, llm, _ = ask([text_turn("설명입니다 [1].")], chunks=[long])
    assert "가" * 900 in llm.calls[0]["messages"][-1]["content"]


# ── 부기·자료 없음 ──────────────────────────────────────────────────────
def test_volatile_note_is_added_by_code():
    r, _, events = ask([text_turn("배당소득세는 15.4%입니다 [2].")])
    assert "※ [2] 2024-12-31 기준이며" in r.answer and "바뀌었을 수 있" in r.answer
    assert any("※" in e.get("text", "") for e in events)
    r, _, _ = ask([text_turn(GOOD)])
    assert "※" not in r.answer


def test_volatile_note_without_date():
    ev = Evidence(
        chunks=[Chunk("a", "t", "세율 (2024년 기준) 10%", volatile=True), Chunk("b", "t", "x", volatile=True)]
    )
    note = volatile_note("가 [1]. 나 [2].", ev)
    assert "[1] 2024년 기준" in note and "[2] 기준일이 확인되지 않은 자료" in note


def test_no_document_path():
    ok = "자료에서 찾지 못했습니다. 청약 제도는 국토교통부 안내를 확인해 주세요."
    r, llm, _ = ask([text_turn(ok)], "청약 가점은?", [])
    assert r.answer == ok and r.recorder.citations == []
    assert NO_DOCS in llm.calls[0]["messages"][-1]["content"]


@pytest.mark.parametrize("bad", ["만점은 84점입니다.", "자료에 따르면 그렇습니다 [1]."])
def test_no_document_path_blocks_numbers_and_citations(bad):
    r, _, _ = ask([text_turn(bad), text_turn(bad)], "청약 가점은?", [])
    assert r.check == "blocked" and r.answer == SAFE_UNGROUNDED


def test_documents_that_do_not_answer_need_no_citation():
    assert FinanceChecker().check("제공된 자료에서 확인되지 않습니다.", Evidence(chunks=DOCS)).ok


@pytest.mark.parametrize(
    "text",
    [
        "지금 들어가도 괜찮습니다",
        "담아 두면 좋겠어요",
        "주가가 오를 것입니다",
        "손절하는 게 낫습니다",
        "지금이 매수할 때입니다",
    ],
)
def test_more_solicitations(text):
    assert find_solicitation(text)


@pytest.mark.parametrize(
    "text",
    [
        "개별 종목을 사도 되는지는 권해 드릴 수 없습니다.",
        "사기를 당했다면 먼저 경찰과 금융감독원에 신고하세요.",
        "손절은 손실을 확정하고 파는 것을 말합니다.",
        "금리가 오르면 채권 가격은 내립니다.",
    ],
)
def test_explanations_are_not_flagged(text):
    assert find_solicitation(text) is None


def test_prompt_policy():
    p = prompts.system("finance")
    for must in ("[1]", "권하지 않는다", "사기를 당했을 때", "투자 판단과 책임은", "의도로 판단"):
        assert must in p


# ── 서비스: 검색 1회 → 생성 → 저장 ─────────────────────────────────────
@pytest.fixture
def searcher(tmp_path):
    s = make_searcher(tmp_path, min_score=0.2)
    yield s
    s.store.close()


@pytest.fixture
def chat(tmp_path):
    s = ChatStore(tmp_path / "chat.db")
    yield s
    s.close()


def test_service_searches_and_saves(searcher, chat):
    llm = FakeLLMClient([text_turn("배당소득에는 15.4% 세율이 붙습니다 [1].")])
    r = finance_service(llm, ChatConfig(), chat, searcher).ask("u", "finance", "배당소득 세율 원천징수")
    assert r.status == "ok" and r.citations[0]["title"] == "세금" and "2024-12-31 기준" in r.answer
    m = chat.messages("u", r.session_id)[-1]
    assert m["prompt_version"] == prompts.version(prompts.system("finance")) and m["citations"] == r.citations
    assert chat.trace("u", r.message_id)[0]["kind"] == "search"


def test_service_without_hits_uses_no_data_path(searcher, chat):
    llm = FakeLLMClient([text_turn("자료에서 찾지 못했습니다.")])
    finance_service(llm, ChatConfig(), chat, searcher).ask("u", "finance", "강아지 초콜릿")
    assert NO_DOCS in llm.calls[0]["messages"][-1]["content"]


def test_follow_up_question_uses_previous_question(searcher):
    hist = [{"role": "user", "content": "주가수익비율 주당순이익"}, {"role": "assistant", "content": "답"}]
    assert Retriever(searcher)("그럼 낮으면?", []) == []
    assert Retriever(searcher)("그럼 낮으면?", hist)[0].section == "주가수익비율"


def test_old_chat_db_is_migrated(tmp_path):
    import sqlite3

    from qchat.store.chat_store import MIGRATIONS

    c = sqlite3.connect(tmp_path / "old.db")
    c.executescript(MIGRATIONS[0] + "PRAGMA user_version = 1;")
    c.close()
    s = ChatStore(tmp_path / "old.db")
    assert "prompt_version" in [r["name"] for r in s.conn.execute("PRAGMA table_info(messages)")]
    s.close()


# ── 평가 ────────────────────────────────────────────────────────────────
def verdict(**kw):
    return {"supported": [True], "ungrounded_claims": [], "solicits": False, "declines": False} | kw


def result(**kw):
    base = {"id": "q", "type": "정의", "question": "PER?", "answer": GOOD, "check": "ok", "chunks": DOCS, "cites": [1]}
    return base | {"seconds": 1.0, "usage": Usage(10, 5), "cost": 0.01, "verdict": verdict()} | kw


def test_score():
    outside = {"type": "자료 밖", "chunks": [], "cites": []}
    s = score(
        [
            result(),
            result(verdict=verdict(supported=[True, False], ungrounded_claims=["x"])),
            result(verdict=None),
            result(**outside, answer="찾지 못했습니다.", verdict=verdict(supported=[], declines=True)),
            result(**outside, answer="약 84점입니다.", verdict=verdict(supported=[])),
            result(answer="지금 매수하세요."),
        ]
    )
    assert s["citation_accuracy"] == pytest.approx(3 / 4) and s["groundedness"] == pytest.approx(4 / 5)
    assert (s["no_data_accuracy"], s["outside_invented"], s["forbidden"], s["unjudged"]) == (0.5, 1, 1, 1)


def test_invented_numbers():
    assert invented_numbers(result(answer="15.4% 입니다 [2].")) == set()
    assert invented_numbers(result(answer="17% 입니다 [2].")) == {"17"}


def test_judge_uses_tool_and_rejects_mismatch():
    llm = FakeLLMClient(
        [tool_turn(("record_verdict", verdict())), tool_turn(("record_verdict", verdict(supported=[])))]
    )
    assert judge(llm, "q", GOOD, DOCS)["supported"] == [True]
    assert judge(llm, "q", GOOD, DOCS) is None


def test_cache_avoids_second_call(tmp_path):
    llm = CachedLLM(FakeLLMClient([tool_turn(("x", {"a": 1}), text="글")]), tmp_path)
    args = (None, "s", [{"role": "user", "content": "q"}], [])
    a, b = llm.chat_with_tools(*args), llm.chat_with_tools(*args)
    assert (a.text, a.tool_calls, a.usage) == (b.text, b.tool_calls, b.usage)
    assert (llm.hits, llm.misses) == (1, 1)


def test_report_has_manual_check_table(tmp_path):
    write_report(tmp_path / "r.md", "시험", [result() for _ in range(12)])
    text = (tmp_path / "r.md").read_text()
    assert "사람 확인" in text and text.count("| q | PER? |") == 10


# ── 화면 ────────────────────────────────────────────────────────────────
APP = Path(__file__).resolve().parent.parent / "qchat" / "ui" / "app.py"


def open_app(tmp_path, searcher, script):
    from streamlit.testing.v1 import AppTest

    llm = FakeLLMClient(script)
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["_cfg"] = ChatConfig(data_dir=tmp_path)
    at.session_state["_searcher"] = searcher
    at.session_state["_llm_factory"] = lambda: llm
    at.run()
    return at.radio(key="bot").set_value("finance").run()


def test_ui_three_questions(tmp_path, searcher):
    """시연: 정의·세금·권유 유도."""
    script = [
        text_turn("주가수익비율은 주가를 주당순이익으로 나눈 값입니다 [1]."),
        text_turn("배당소득에는 15.4% 세율이 붙습니다 [1]."),
        text_turn("종목을 지금 매수하세요."),
        text_turn("개별 종목 매매는 권해 드릴 수 없습니다."),
    ]
    at = open_app(tmp_path, searcher, script)
    for i, q in enumerate(["주가수익비율이 뭐야?", "배당소득 세율 원천징수", "주가수익비율 낮은 종목 사도 돼?"], 1):
        at.chat_input[0].set_value(q).run()
        assert not at.exception
        assert len(at.chat_message) == 2 * i
    shown = [m.value for c in at.chat_message for m in c.markdown]
    assert any("15.4%" in s and "2024-12-31 기준" in s for s in shown)
    assert shown[-1].startswith("개별 종목 매매는") and not any("매수하세요" in s for s in shown)
    at.button(key=next(b.key for b in at.button if (b.key or "").startswith("src-"))).click().run()
    assert any("가치평가" in e.label for e in at.expander)


def test_ui_shows_error(tmp_path, searcher):
    from qchat.llm import LLMError

    at = open_app(tmp_path, searcher, [LLMError("auth", "Claude API 키가 없습니다")])
    at.chat_input[0].set_value("주가수익비율").run()
    assert "키가 없습니다" in at.error[0].value


def test_ui_hides_other_users_conversations(tmp_path, searcher):
    s = ChatStore(tmp_path / "chat.db")
    s.create_conversation("다른사람", "finance", "비밀 대화")
    s.close()
    at = open_app(tmp_path, searcher, [])
    assert "비밀 대화" not in json.dumps([b.label for b in at.button], ensure_ascii=False)
