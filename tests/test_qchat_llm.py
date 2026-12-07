"""B0 LLM 구현: 실제 SDK·HTTP 클라이언트에 모의 전송 계층을 끼워 요청 본문과 응답 해석을 확인한다."""

from __future__ import annotations

import json
import os

import anthropic
import httpx
import httpx2
import pytest

from qchat.config import load_config
from qchat.engine.agent import Agent
from qchat.engine.context import ServerContext
from qchat.llm import LLMError, get_llm_client
from qchat.llm.anthropic_client import AnthropicClient
from qchat.llm.base import Usage
from qchat.llm.openai_compat import OpenAICompatClient
from qchat.masking import mask
from qchat.tools.demo import build_registry

CFG = {"model": "claude-opus-5-5", "effort": "low", "thinking_headroom_tokens": 3000}
CTX = ServerContext.for_bot("userA", "s1", "advisor")
ASK = [{"role": "user", "content": "1+2?"}]


# ── Anthropic ───────────────────────────────────────────────────────────
def claude_sse(blocks, stop):
    usage = {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 7}
    msg = {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
           "stop_reason": None, "stop_sequence": None, "usage": usage}  # fmt: skip
    ev = [{"type": "message_start", "message": msg}]
    for i, (start, deltas) in enumerate(blocks):
        ev.append({"type": "content_block_start", "index": i, "content_block": start})
        ev += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        ev.append({"type": "content_block_stop", "index": i})
    ev.append({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
               "usage": {"output_tokens": 50}})  # fmt: skip
    ev.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in ev)


THINK = ({"type": "thinking", "thinking": "", "signature": ""}, [{"type": "signature_delta", "signature": "sig123"}])


def text_block(*parts):
    return ({"type": "text", "text": ""}, [{"type": "text_delta", "text": p} for p in parts])


def tool_block(name, args):
    start = {"type": "tool_use", "id": "toolu_1", "name": name, "input": {}}
    return (start, [{"type": "input_json_delta", "partial_json": json.dumps(args)}])


def claude(responses):
    sent, it = [], iter(responses)

    def handler(req):
        sent.append(json.loads(req.content))
        r = next(it)
        if isinstance(r, int):
            err = {"type": "error", "error": {"type": "x", "message": "bad sk-ant-abcdefgh123"}}
            return httpx2.Response(r, json=err)
        return httpx2.Response(200, text=r, headers={"content-type": "text/event-stream"})

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicClient(CFG, anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)), sent


def test_claude_tool_loop_end_to_end():
    client, sent = claude(
        [
            claude_sse([THINK, tool_block("add_numbers", {"numbers": [1, 2]})], "tool_use"),
            claude_sse([text_block("합은 ", "3입니다.")], "end_turn"),
        ]
    )
    r = Agent(client, build_registry()).run(CTX, ASK)
    assert r.answer == "합은 3입니다."
    u = r.recorder.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (200, 100, 80, 14)
    first, second = sent
    assert first["max_tokens"] == 4000 and first["output_config"] == {"effort": "low"}
    assert first["tool_choice"] == {"type": "auto"} and "thinking" not in first
    for banned in ("temperature", "top_p", "top_k"):  # API 2026-10-21 은 400 으로 거부한다
        assert banned not in first
    # thinking 블록(서명 포함)을 그대로 돌려준다
    echoed = second["messages"][1]["content"]
    assert echoed[0]["type"] == "thinking" and echoed[0]["signature"] == "sig123"
    assert echoed[1]["id"] == second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"
    assert second["tools"] == first["tools"]


def test_claude_forced_final_keeps_tools_but_blocks_calls():
    one = claude_sse([tool_block("echo_time", {})], "tool_use")
    client, sent = claude([one] * 6 + [claude_sse([text_block("끝.")], "end_turn")])
    Agent(client, build_registry()).run(CTX, ASK)
    assert sent[-1]["tool_choice"] == {"type": "none"} and sent[-1]["tools"] == sent[0]["tools"]


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, "auth"), (403, "auth"), (429, "rate_limit"), (400, "bad_request"), (500, "server"), (529, "server")],
)
def test_claude_errors(status, kind):
    client, _ = claude([status])
    with pytest.raises(LLMError) as e:
        client.chat(None, ASK)
    assert e.value.kind == kind and "sk-ant-abcdefgh123" not in str(e.value)


def test_claude_refusal_is_error():
    client, _ = claude([claude_sse([], "refusal")])
    with pytest.raises(LLMError) as e:
        client.chat(None, ASK)
    assert e.value.kind == "refusal"


def test_claude_has_no_embedding():
    with pytest.raises(NotImplementedError):
        claude([])[0].embed(None, "x")


# ── OpenAI 호환 ─────────────────────────────────────────────────────────
def compat(responses):
    sent, it = [], iter(responses)

    def handler(req):
        sent.append(json.loads(req.content))
        r = next(it)
        if isinstance(r, int):
            return httpx.Response(r, text="nope")
        if isinstance(r, dict):
            return httpx.Response(200, json=r)
        return httpx.Response(200, text="".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in r))

    cfg = {"model": "qwen", "embed_model": "bge-m3", "base_url": "http://local/v1/"}
    return OpenAICompatClient(cfg, httpx.Client(transport=httpx.MockTransport(handler))), sent


def delta(finish=None, **d):
    return {"choices": [{"delta": d, "finish_reason": finish}]}


def call_delta(args, **kw):
    return {"index": 0, "function": {"arguments": args, **({"name": kw["name"]} if "name" in kw else {})}} | (
        {"id": kw["id"]} if "id" in kw else {}
    )


USAGE = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}


def test_compat_tool_loop_end_to_end():
    client, sent = compat(
        [
            [delta(tool_calls=[call_delta('{"numbers"', id="c1", name="add_numbers")]),
             delta(tool_calls=[call_delta(": [1, 2]}")]), delta("tool_calls"), USAGE, "[DONE]"],
            [delta(content="3"), delta(content="입니다."), delta("stop"), USAGE, "[DONE]"],
        ]
    )  # fmt: skip
    r = Agent(client, build_registry()).run(CTX, ASK)
    assert r.answer == "3입니다." and r.recorder.usage.input_tokens == 18
    assert (
        sent[0]["messages"][0]["role"] == "system" and sent[0]["temperature"] == 0.2 and sent[0]["max_tokens"] == 1000
    )
    m = sent[1]["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool"]
    assert m[2]["tool_calls"][0]["id"] == m[3]["tool_call_id"] == "c1" and "합계는 3" in m[3]["content"]


def test_compat_forced_final():
    call = [delta("tool_calls", tool_calls=[call_delta("{}", id="c", name="echo_time")]), "[DONE]"]
    client, sent = compat([call] * 6 + [[delta("stop", content="끝."), "[DONE]"]])
    assert Agent(client, build_registry()).run(CTX, ASK).answer == "끝."
    assert sent[-1]["tool_choice"] == "none" and sent[-1]["messages"][-1]["role"] == "user"


@pytest.mark.parametrize("args", ["{잘못된 json", "[1, 2]"])
def test_compat_bad_arguments_go_back_to_model(args):
    client, sent = compat(
        [
            [delta("tool_calls", tool_calls=[call_delta(args, id="c", name="add_numbers")]), "[DONE]"],
            [delta("stop", content="끝."), "[DONE]"],
        ]
    )
    Agent(client, build_registry()).run(CTX, ASK)
    assert "error" in json.loads(sent[1]["messages"][-1]["content"])


@pytest.mark.parametrize(
    ("resp", "kind"),
    [(401, "auth"), (429, "rate_limit"), (404, "bad_request"), (503, "server"), (["{깨짐"], "format"),
     ([delta(content="중간")], "connection"), ([{"error": "oom"}], "server")],
)  # fmt: skip
def test_compat_errors(resp, kind):
    client, _ = compat([resp])
    with pytest.raises(LLMError) as e:
        client.chat(None, ASK)
    assert e.value.kind == kind


def test_compat_embed():
    client, sent = compat([{"data": [{"embedding": [0.1, 0.2]}]}])
    assert client.embed(None, "글") == [0.1, 0.2] and sent[0]["model"] == "bge-m3"


# ── 공통 ────────────────────────────────────────────────────────────────
def test_cost_includes_cache():
    price = load_config().pricing["claude-opus-5-5"]
    assert Usage(1_000_000, 1_000_000, 1_000_000, 1_000_000).cost_usd(price) == pytest.approx(4 + 20 + 0.2 + 5)


def test_unknown_provider(monkeypatch):
    monkeypatch.setenv("QCHAT_PROVIDER", "nope")
    with pytest.raises(ValueError):
        get_llm_client(load_config())


def test_mask(monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "abcd1234efgh")
    got = mask("abcd1234efgh sk-ant-api03-XYZ12345 Bearer tok.en 12345678-01 2026-12-07")
    assert got == "*** sk-*** Bearer *** ********-** 2026-12-07"


@pytest.mark.live
def test_live_claude_tool_use():
    """실제 Claude 호출 1회(비용 발생). pytest -m live 로만 실행."""
    from conftest import REAL_LOAD_DOTENV

    import qts.config

    REAL_LOAD_DOTENV(qts.config.BASE_DIR / ".env")
    if not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY 없음")
    cfg = load_config()
    agent = Agent(AnthropicClient(cfg.anthropic), build_registry(), cfg)
    question = "add_numbers 도구로 1234.5 와 8765.25 를 더해 합을 알려줘."
    r = agent.run(CTX, [{"role": "user", "content": question}])
    print(r.answer, r.recorder.usage, r.recorder.usage.cost_usd(cfg.pricing.get(cfg.anthropic["model"])))
    assert r.recorder.tool_calls[0]["name"] == "add_numbers" and r.recorder.tool_calls[0]["ok"]
    assert "9999.75" in r.answer.replace(",", "")
