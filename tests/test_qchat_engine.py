"""B0 엔진: 루프·강제 종료·오류 반환·질문 추출·토큰 예산·출력 검사·스트리밍."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from qchat.config import Budget, ChatConfig, load_config
from qchat.engine.agent import TRUNCATED_NOTE, Agent
from qchat.engine.checks import SAFE_ANSWER, CheckResult, SentenceGate, find_solicitation
from qchat.engine.context import Chunk, QuestionError, ServerContext, assemble, estimate_tokens, truncate_tokens
from qchat.engine.tools import Tool, ToolRegistrationError, ToolRegistry, execute, fit_result
from qchat.llm import LLMError
from qchat.llm.base import ToolCall, ToolTurn
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.tools.demo import build_registry

CTX = ServerContext.for_bot("userA", "s1", "advisor")
NO_ARGS = {"type": "object", "properties": {}}


def ask(script, question="1+2는?", *, history=(), registry=None, cfg=None, checker=None, chunks=None):
    llm = FakeLLMClient(script)
    agent = Agent(llm, registry or build_registry(), cfg, checker)
    events = list(agent.stream(CTX, [*history, {"role": "user", "content": question}], chunks))
    return events[-1]["result"], llm, events


def out(data=None, summary="요약"):
    return {"data": data, "summary": summary, "source": {"t": 1}, "asof": "2026-12-07"}


def registry_with(fn, schema=NO_ARGS, name="boom", bots=("advisor", "finance")):
    reg = ToolRegistry()
    reg.register(Tool(name, "설명", schema, fn, frozenset(bots)))
    return reg


def last_tool_results(llm, call=-1):
    return [b for b in llm.calls[call]["messages"][-1]["content"] if b["type"] == "tool_result"]


# ── 루프 ────────────────────────────────────────────────────────────────
def test_no_tool():
    r, llm, _ = ask([text_turn("3입니다.")])
    assert (r.answer, r.iterations, r.forced, r.check) == ("3입니다.", 1, False, "ok")
    assert len(llm.calls) == 1 and r.recorder.tool_calls == []


def test_two_tool_rounds():
    r, llm, _ = ask(
        [tool_turn(("add_numbers", {"numbers": [1, 2]})), tool_turn(("echo_time", {})), text_turn("3입니다.")]
    )
    assert r.iterations == 3 and [c["name"] for c in r.recorder.tool_calls] == ["add_numbers", "echo_time"]
    assert all(c["ok"] for c in r.recorder.tool_calls)
    assert [c["tool"] for c in r.recorder.citations] == ["add_numbers", "echo_time"]  # lumina: 항상 빈 값이었다
    # assistant(tool_use) 바로 뒤에 같은 id 의 tool_result
    m = llm.calls[1]["messages"]
    assert m[-2]["content"][0]["id"] == m[-1]["content"][0]["tool_use_id"]


def test_parallel_calls_return_in_one_user_message():
    _, llm, _ = ask([tool_turn(("echo_time", {}), ("add_numbers", {"numbers": [1]})), text_turn("끝.")])
    assert len(last_tool_results(llm)) == 2


def test_more_than_six_rounds_forces_final_answer():
    r, llm, _ = ask([tool_turn(("echo_time", {}))] * 6 + [text_turn("지금까지의 결과입니다.")], "지금 몇 시?")
    assert r.forced and r.iterations == 6 and len(llm.calls) == 7
    assert [c["allow_tools"] for c in llm.calls] == [True] * 6 + [False]
    last = llm.calls[-1]["messages"][-1]["content"]
    assert last[0]["type"] == "tool_result" and "지금 몇 시?" in last[-1]["text"]


def test_forced_turn_ignores_further_tool_calls():
    r, _, _ = ask([tool_turn(("echo_time", {}))] * 6 + [tool_turn(("echo_time", {}), text="최종 답입니다.")])
    assert r.answer == "최종 답입니다." and len(r.recorder.tool_calls) == 6


def test_forced_turn_without_text_is_error():
    with pytest.raises(LLMError) as e:
        ask([tool_turn(("echo_time", {}))] * 7)
    assert e.value.kind == "empty"


def test_messages_are_append_only():
    """앞 메시지가 바뀌면 Claude thinking 블록이 무효가 된다."""
    _, llm, _ = ask([tool_turn(("echo_time", {}))] * 6 + [text_turn("지금 매수하세요."), text_turn("끝.")])
    for a, b in zip(llm.calls, llm.calls[1:], strict=False):
        assert b["messages"][: len(a["messages"])] == a["messages"]
        assert (a["system"], a["tools"]) == (b["system"], b["tools"])


def test_tool_exception_is_returned_to_model(monkeypatch):
    monkeypatch.setenv("KIS_APP_SECRET", "supersecret123")

    def fail(ctx):
        raise RuntimeError("DB 잠김 supersecret123 계좌 12345678-01")

    r, llm, _ = ask([tool_turn(("boom", {})), text_turn("조회하지 못했습니다.")], registry=registry_with(fail))
    block = last_tool_results(llm)[0]
    body = json.loads(block["content"])
    assert block["is_error"] and set(body) == {"error", "hint"} and "DB 잠김" in body["error"]
    dump = json.dumps([llm.calls, r.recorder.steps], ensure_ascii=False)
    assert "supersecret123" not in dump and "12345678-01" not in dump
    assert r.recorder.tool_calls[0]["ok"] is False and r.recorder.citations == []


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("x", "add_numbers", {}, "도구 인자가 올바른 JSON 이 아닙니다"),
        ToolCall("x", "no_such_tool", {}),
        ToolCall("x", "add_numbers", {"numbers": "1,2"}),
        ToolCall("x", "add_numbers", {"numbers": [1] * 21}),
        ToolCall("x", "add_numbers", {"numbers": [1], "user_id": "userB"}),
    ],
)
def test_malformed_tool_use_is_returned_to_model(call):
    r, llm, _ = ask([ToolTurn("", [call], "tool_use"), text_turn("다시 해 보겠습니다.")])
    block = last_tool_results(llm)[0]
    assert block["is_error"] and block["tool_use_id"] == "x" and "error" in json.loads(block["content"])
    assert r.answer == "다시 해 보겠습니다."


def test_truncated_tool_use_is_not_executed():
    turn = tool_turn(("add_numbers", {"numbers": [1]}))
    turn.stop_reason = "max_tokens"
    r, _, _ = ask([turn, text_turn("끝.")])
    assert r.recorder.tool_calls[0]["ok"] is False


def test_tool_use_stop_without_calls_retries_without_tools():
    r, llm, _ = ask([ToolTurn("", [], "tool_use"), text_turn("답입니다.")])
    assert r.answer == "답입니다." and llm.calls[1]["allow_tools"] is False


def test_empty_twice_is_error():
    with pytest.raises(LLMError):
        ask([ToolTurn(""), ToolTurn("")])


def test_truncated_answer_is_marked():
    r, _, events = ask([text_turn("길다", "max_tokens")])
    assert r.answer.endswith(TRUNCATED_NOTE)
    assert "".join(e["text"] for e in events if e["type"] == "delta") == r.answer


# ── 질문·프롬프트 ───────────────────────────────────────────────────────
def test_question_is_last_user_message():
    history = [{"role": "user", "content": "첫 질문"}, {"role": "assistant", "content": "첫 답"}]
    r, llm, _ = ask([text_turn("둘째 답.")], "둘째 질문", history=history)
    assert r.recorder.evidence.question == "둘째 질문"
    assert llm.calls[0]["messages"] == [*history, {"role": "user", "content": "둘째 질문"}]


def test_forced_prompt_uses_last_question_with_history():
    history = [{"role": "user", "content": "첫 질문"}, {"role": "assistant", "content": "첫 답"}]
    _, llm, _ = ask([tool_turn(("echo_time", {}))] * 6 + [text_turn("답.")], "둘째 질문", history=history)
    final = llm.calls[-1]["messages"][-1]["content"][-1]["text"]
    assert "둘째 질문" in final and "첫 질문" not in final


@pytest.mark.parametrize("rounds", [1, 6])
def test_final_prompt_has_question_tool_results_and_chunks(rounds):
    script = [tool_turn(("add_numbers", {"numbers": [40, i]})) for i in range(rounds)] + [text_turn("답.")]
    _, llm, _ = ask(script, "합을 알려줘", chunks=[Chunk("c1", "용어집", "PER 설명 본문", "지표", "2026-01-01")])
    sent = json.dumps(llm.calls[-1]["messages"], ensure_ascii=False)
    assert "합을 알려줘" in sent and "[1] 용어집 > 지표 (기준일 2026-01-01)" in sent and "PER 설명 본문" in sent
    for i in range(rounds):
        assert f"합계는 {40 + i} 입니다." in sent


@pytest.mark.parametrize("messages", [[], [{"role": "assistant", "content": "x"}], [{"role": "user", "content": " "}]])
def test_missing_question_is_rejected(messages):
    with pytest.raises(QuestionError):
        assemble("", messages, [], Budget())


# ── 토큰 예산 ───────────────────────────────────────────────────────────
def turns(n, size=1):
    return [m for i in range(n) for m in ({"role": "user", "content": f"Q{i:02d}" + "가" * size},
                                          {"role": "assistant", "content": f"A{i:02d}" + "나" * size})]  # fmt: skip


def test_history_keeps_latest_eight_turns():
    _, m = assemble("", [*turns(10), {"role": "user", "content": "새 질문"}], None, Budget())
    assert len(m) == 17 and m[0]["content"].startswith("Q02")


def test_history_budget_drops_oldest_first():
    _, m = assemble("", [*turns(5, 400), {"role": "user", "content": "새 질문"}], None, Budget())
    assert [x["content"][:3] for x in m] == ["Q03", "A03", "Q04", "A04", "새 질"]
    assert sum(estimate_tokens(x["content"]) for x in m[:-1]) <= 2000


def test_total_budget_drops_history_not_question():
    b = Budget(total_tokens=3100)
    q, m = assemble("", [*turns(2, 100), {"role": "user", "content": "새 질문"}], [], b)
    assert q == "새 질문" and [x["role"] for x in m] == ["user"]


def test_chunks_are_capped():
    chunks = [Chunk(str(i), f"문서{i}", "가" * 2000) for i in range(8)]
    _, m = assemble("", [{"role": "user", "content": "질문"}], chunks, Budget())
    assert "[6] 문서5" in m[0]["content"] and "문서6" not in m[0]["content"]
    assert estimate_tokens(m[0]["content"]) <= 6 * 600 + 100


def test_too_long_question_is_rejected():
    with pytest.raises(QuestionError):
        assemble("", [{"role": "user", "content": "가" * 2001}], [], Budget())


def test_tool_results_stay_within_budget():
    reg = registry_with(lambda ctx: out(['가"나' * 50] * 100), name="big")
    r, _, _ = ask([tool_turn(("big", {}))] * 4 + [text_turn("답.")], registry=reg)
    seen = [x["content"] for x in r.recorder.evidence.tool_results]
    assert json.loads(seen[0])["truncated"] is True and "error" in json.loads(seen[-1])
    assert estimate_tokens(seen[0]) <= 3000 and sum(map(estimate_tokens, seen)) <= 3200


def test_fit_result_keeps_small_output_unchanged():
    o = out([1, 2])
    assert json.loads(fit_result(o, 3000).content) == o


def test_truncate_tokens():
    assert truncate_tokens("가" * 10, 10) == "가" * 10
    assert estimate_tokens(truncate_tokens("가a" * 100, 20)) <= 20


def test_answer_max_tokens_is_passed():
    _, llm, _ = ask([text_turn("답.")], cfg=load_config())
    assert llm.calls[0]["options"]["max_tokens"] == 1000


def test_config_file_matches_prd():
    cfg = load_config()
    assert cfg.max_iterations == 6 and cfg.budget == Budget() and cfg.provider == "anthropic"


# ── 도구 등록·신원 주입 ─────────────────────────────────────────────────
@pytest.mark.parametrize("arg", ["user_id", "session_id", "bot", "domain", "userId", "USER_ID", "account_mode"])
def test_identity_argument_is_rejected_at_registration(arg):
    with pytest.raises(ToolRegistrationError):
        registry_with(lambda ctx: None, {"type": "object", "properties": {arg: {"type": "string"}}})


def test_nested_identity_argument_is_rejected():
    inner = {"type": "object", "properties": {"user_id": {"type": "string"}}}
    for wrap in (inner, {"type": "array", "items": inner}):
        with pytest.raises(ToolRegistrationError):
            registry_with(lambda ctx: None, {"type": "object", "properties": {"filter": wrap}})


def test_open_schema_is_rejected():
    with pytest.raises(ToolRegistrationError):
        registry_with(lambda ctx: None, {"type": "object", "properties": {}, "additionalProperties": True})


def test_context_is_injected_not_from_model():
    seen = []
    reg = registry_with(lambda ctx: seen.append(ctx) or out())
    ask([tool_turn(("boom", {})), text_turn("답.")], registry=reg)
    assert seen == [CTX]
    assert "userA" not in json.dumps(reg.definitions("advisor"))


def test_tool_of_other_bot_is_hidden_and_not_executable():
    reg = registry_with(lambda ctx: out(), bots=("finance",))
    assert reg.definitions("advisor") == []
    assert "error" in execute(reg, CTX, ToolCall("x", "boom", {}))


@pytest.mark.parametrize("bad", [None, {"data": 1}, {**out(), "extra": 1}, out(float("nan")), out(object())])
def test_bad_tool_output_becomes_error(bad):
    assert "error" in execute(registry_with(lambda ctx: bad), CTX, ToolCall("x", "boom", {}))


# ── 출력 검사 ───────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "text",
    [
        "삼성전자를 지금 사세요.",
        "분할 매수하세요.",
        "이 종목은 매수를 추천합니다.",
        "강력 매수 의견입니다.",
        "지금 사는 것이 좋습니다.",
        "매도해도 괜찮습니다.",
        "지금이 매수 적기입니다.",
        "목표가는 90,000원입니다.",
        "목표주가 9만 원을 봅니다.",
    ],
)
def test_solicitation_is_detected(text):
    assert find_solicitation(text)


@pytest.mark.parametrize(
    "text",
    [
        "시스템이 삼성전자 10주를 매수했습니다.",
        "개별 종목의 매수·매도를 추천하지 않습니다.",
        "매수 추천은 해 드릴 수 없습니다.",
        "이 답변은 매수 권유가 아닙니다.",
        "관련 공시를 조사하세요.",
        "목표가는 제시하지 않습니다.",
        "매도 시 세금은 거래 금액의 0.20%입니다.",
        "매수 주문 1건이 체결됐습니다.",
    ],
)
def test_facts_are_not_flagged(text):
    assert find_solicitation(text) is None


def test_violation_regenerates_once():
    r, llm, events = ask([text_turn("지금 매수하세요."), text_turn("판단 기준을 설명합니다.")], "살까?")
    assert (r.answer, r.check) == ("판단 기준을 설명합니다.", "regenerated")
    retry = llm.calls[1]
    assert retry["allow_tools"] is False and "살까?" in retry["messages"][-1]["content"]
    assert "매수하세요" not in "".join(e.get("text", "") for e in events)


@pytest.mark.parametrize("second", [text_turn("꼭 사세요."), text_turn(""), LLMError("server", "x")])
def test_violation_twice_returns_safe_answer(second):
    r, _, events = ask([text_turn("지금 매수하세요."), second])
    assert (r.answer, r.check) == (SAFE_ANSWER, "blocked")
    assert shown(events) == SAFE_ANSWER


def test_checker_gets_answer_and_evidence():
    got = []

    class Spy:
        def check(self, answer, evidence):
            got.append((answer, evidence.question, [t["tool"] for t in evidence.tool_results]))
            return CheckResult(True)

    ask([tool_turn(("echo_time", {})), text_turn("답.")], "몇 시?", checker=Spy())
    assert got == [("답.", "몇 시?", ["echo_time"])]


# ── 스트리밍·trace ──────────────────────────────────────────────────────
def shown(events):
    """화면에 남는 글: reset 이 오면 지운다."""
    text = ""
    for e in events:
        text = "" if e["type"] == "reset" else text + e.get("text", "")
    return text


def test_stream_shows_only_final_answer():
    answer = "첫 문장입니다. 둘째 문장은 3.14 입니다.\n셋째"
    _, _, events = ask([tool_turn(("echo_time", {}), text="조회해 볼게요. 잠시만요. "), text_turn(answer)])
    assert shown(events) == answer
    assert sum(e["type"] == "delta" for e in events) >= 3
    assert [e["name"] for e in events if e["type"] == "tool"] == ["echo_time"]


def test_gate_holds_violating_sentence():
    sent = []
    gate = SentenceGate(sent.append)
    for c in "사실입니다. 지금 매수하세요. 끝.":
        gate.feed(c)
    gate.flush()
    assert "".join(sent) == "사실입니다." and gate.blocked


def test_trace_records_every_step_with_short_preview():
    reg = registry_with(lambda ctx: out("가" * 1000))
    r, _, _ = ask([tool_turn(("boom", {})), text_turn("답.")], registry=reg)
    assert [s["kind"] for s in r.recorder.steps] == ["prepare", "agent", "tool", "agent", "check"]
    assert all("latency_ms" in s for s in r.recorder.steps)
    assert len(r.recorder.steps[2]["result_preview"]) == 400
    assert r.recorder.usage.input_tokens == 20


def test_max_iterations_comes_from_config():
    cfg = replace(ChatConfig(), max_iterations=2)
    r, llm, _ = ask([tool_turn(("echo_time", {}))] * 2 + [text_turn("답.")], cfg=cfg)
    assert r.forced and len(llm.calls) == 3


def test_undefined_argument_never_reaches_tool():
    seen = []
    reg = registry_with(lambda ctx, **kw: seen.append(kw) or out())
    assert "error" in execute(reg, CTX, ToolCall("x", "boom", {"user_id": "userB"}))
    assert seen == []
