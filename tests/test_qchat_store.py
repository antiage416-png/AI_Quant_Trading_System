"""B0 대화 저장: 사용자 격리·실패 턴 제외·비용·CLI."""

from __future__ import annotations

import pytest

from qchat import cli
from qchat.config import ChatConfig
from qchat.engine.agent import Agent
from qchat.engine.service import ChatService
from qchat.llm import LLMError
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.store import ChatStore, ConversationNotFound
from qchat.tools.demo import build_registry


@pytest.fixture
def store(tmp_path):
    s = ChatStore(tmp_path / "chat.db")
    yield s
    s.close()


def service(store, script, **cfg):
    llm = FakeLLMClient(script)
    return ChatService(Agent(llm, build_registry(), ChatConfig(**cfg)), store), llm


def test_history_is_carried_within_session(store):
    svc, llm = service(store, [text_turn("첫 답."), text_turn("둘째 답.")])
    r = svc.ask("userA", "advisor", "첫 질문")
    svc.ask("userA", "advisor", "둘째 질문", r.session_id)
    assert [m["content"] for m in llm.calls[1]["messages"]] == ["첫 질문", "첫 답.", "둘째 질문"]


def test_other_user_cannot_see_conversation(store):
    svc, llm = service(store, [text_turn("비밀 답."), text_turn("B 답.")])
    a = svc.ask("userA", "advisor", "A의 비밀 질문")
    svc.ask("userB", "advisor", "B 질문")
    assert "비밀" not in str(llm.calls[1]["messages"])
    with pytest.raises(ConversationNotFound):
        svc.ask("userB", "advisor", "이어서", a.session_id)
    for call in (
        lambda: store.history("userB", a.session_id),
        lambda: store.messages("userB", a.session_id),
        lambda: store.trace("userB", a.message_id),
        lambda: store.add_user_message("userB", a.session_id, "x"),
    ):
        with pytest.raises(ConversationNotFound):
            call()
    assert [c["title"] for c in store.list_conversations("userB", "advisor")] == ["B 질문"]
    assert len(store.messages("userA", a.session_id)) == 2 and len(llm.calls) == 2


def test_sessions_and_bots_are_separate(store):
    svc, llm = service(store, [text_turn("답1."), text_turn("답2.")])
    r = svc.ask("userA", "advisor", "첫 대화")
    svc.ask("userA", "advisor", "다른 대화")
    assert "첫 대화" not in str(llm.calls[1]["messages"])
    with pytest.raises(ConversationNotFound):
        svc.ask("userA", "finance", "봇 바꿔 이어서", r.session_id)
    with pytest.raises(ValueError):
        svc.ask("userA", "hacker", "x")


def test_llm_failure_is_saved_as_error_and_left_out_of_history(store):
    svc, llm = service(store, [text_turn("답1."), LLMError("server", "서버 오류"), text_turn("답3.")])
    r = svc.ask("userA", "finance", "질문1")
    bad = svc.ask("userA", "finance", "질문2", r.session_id)
    assert bad.status == "error"
    saved = store.messages("userA", r.session_id)
    assert [(m["role"], m["status"]) for m in saved][-1] == ("assistant", "error")
    svc.ask("userA", "finance", "질문3", r.session_id)
    assert [m["content"] for m in llm.calls[2]["messages"]] == ["질문1", "답1.", "질문3"]


def test_failure_after_tool_keeps_trace_and_tokens(store):
    svc, _ = service(store, [tool_turn(("echo_time", {})), LLMError("rate_limit", "한도")])
    r = svc.ask("userA", "finance", "질문")
    m = store.messages("userA", r.session_id)[-1]
    assert m["status"] == "error" and m["input_tokens"] == 10 and m["tool_calls"][0]["name"] == "echo_time"
    assert store.trace("userA", r.message_id)[-1]["error"].startswith("rate_limit")


def test_unexpected_error_is_saved_and_raised(store):
    svc, _ = service(store, [RuntimeError("버그")])
    with pytest.raises(RuntimeError):
        svc.ask("userA", "finance", "질문")
    cid = store.list_conversations("userA", "finance")[0]["id"]
    assert store.messages("userA", cid)[-1]["status"] == "error" and store.history("userA", cid) == []


def test_closed_stream_is_saved_as_error(store):
    svc, _ = service(store, [tool_turn(("echo_time", {})), text_turn("답.")])
    gen = svc.stream("userA", "finance", "질문")
    next(gen)
    gen.close()
    cid = store.list_conversations("userA", "finance")[0]["id"]
    assert store.messages("userA", cid)[-1]["status"] == "error"


def test_success_saves_citations_tools_cost(store):
    svc, _ = service(
        store,
        [tool_turn(("add_numbers", {"numbers": [1, 2]})), text_turn("3입니다.")],
        pricing={"fake": {"input": 4.0, "output": 20.0}},
    )
    r = svc.ask("userA", "advisor", "1+2?")
    m = store.messages("userA", r.session_id)[-1]
    assert m["citations"][0]["tool"] == "add_numbers" and m["tool_calls"][0]["ok"]
    assert (m["input_tokens"], m["output_tokens"]) == (20, 10)
    assert m["cost_usd"] == pytest.approx((20 * 4 + 10 * 20) / 1e6)


def test_unknown_price_is_null_not_zero(store):
    svc, _ = service(store, [text_turn("답.")])
    assert svc.ask("userA", "advisor", "질문").cost_usd is None


def test_history_limit(store):
    svc, llm = service(store, [text_turn(f"답{i}.") for i in range(11)])
    sid = svc.ask("userA", "advisor", "질문0").session_id
    for i in range(1, 11):
        svc.ask("userA", "advisor", f"질문{i}", sid)
    sent = llm.calls[-1]["messages"]
    assert len(sent) == 17 and sent[0]["content"] == "질문2"


def test_reopen_keeps_data(tmp_path):
    s = ChatStore(tmp_path / "chat.db")
    cid = s.create_conversation("u", "advisor", "제목")
    s.close()
    s = ChatStore(tmp_path / "chat.db")
    assert s.get_conversation("u", cid)["title"] == "제목"
    s.close()


def test_cli_ask_with_fake_llm(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    assert cli.main(["ask", "--bot", "advisor", "--provider", "fake", "1+2+3?"]) == 0
    got = capsys.readouterr()
    assert "합계는 6" in got.out and "add_numbers" in got.out and (tmp_path / "chat.db").exists()


def test_cli_unknown_session(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    assert cli.main(["ask", "--bot", "advisor", "--provider", "fake", "--session", "nope", "q"]) == 2


def test_cli_without_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "QCHAT_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    assert cli.main(["ask", "--bot", "advisor", "PER?"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
