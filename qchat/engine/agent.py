# 출처: domain-rag-lab app/services/orchestrator.py @ 85b2959 (반복 한도·강제 종료·도구 이력),
#       lumina-invest app/services/langgraph_agent.py @ 3459717 (그래프 뼈대만)
# 변경: 네이티브 tool use, 서버 컨텍스트 주입, 토큰 예산, 출력 검사, 스트리밍. 장기 기억 저장은 없앰(PRD §6).
"""에이전트 루프: prepare → agent ⇄ tools → finalize (PRD §3.2).

메시지는 뒤에 붙이기만 한다. 앞부분을 고치면 Claude 의 thinking 블록이 무효가 되고 프롬프트 캐시도 깨진다.
"""

from __future__ import annotations

import operator
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

# 대화·계좌 내용이 LangSmith 로 나가지 않게 추적을 끈다(환경변수가 켜져 있어도).
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langgraph.config import get_stream_writer  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.runtime import Runtime  # noqa: E402

from ..config import ChatConfig  # noqa: E402
from ..llm.base import LLMClient, LLMError, ToolTurn, Usage  # noqa: E402
from ..masking import mask, mask_obj  # noqa: E402
from . import prompts  # noqa: E402
from .checks import CheckResult, Evidence, OutputChecker, SentenceGate, SolicitationChecker  # noqa: E402
from .citations import doc_citations  # noqa: E402
from .context import Chunk, ServerContext, assemble, estimate_tokens  # noqa: E402
from .tools import ToolRegistry, execute, fit_result  # noqa: E402

TRUNCATED_NOTE = "\n\n(답변이 길어 중간에 잘렸습니다.)"


@dataclass
class Recorder:
    """한 번의 질문에 대한 기록. 중간에 실패해도 그때까지의 사용량·trace 가 남는다."""

    preview_chars: int = 400
    usage: Usage = field(default_factory=Usage)
    steps: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    evidence: Evidence = field(default_factory=Evidence)

    def step(self, kind: str, started: float, **info: Any) -> None:
        latency = int((time.monotonic() - started) * 1000)
        self.steps.append({"n": len(self.steps) + 1, "kind": kind, "latency_ms": latency, **mask_obj(info)})

    def preview(self, text: str) -> str:
        return mask(text)[: self.preview_chars]


@dataclass
class RunContext:
    server: ServerContext
    recorder: Recorder
    messages: list[dict]
    chunks: list[Chunk] | None
    system: str


@dataclass
class AgentResult:
    answer: str
    iterations: int
    forced: bool
    check: str  # ok | regenerated | blocked
    recorder: Recorder


class State(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    question: str
    iteration: int
    tool_tokens_left: int
    force: bool
    turn: ToolTurn
    answer: str
    check: str


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        cfg: ChatConfig | None = None,
        checker: OutputChecker | None = None,
        *,
        system: str | None = None,
        finisher: Callable[[str, Evidence], str] | None = None,
    ):
        """system: 기본(봇별 프롬프트) 대신 쓸 시스템 프롬프트. finisher(답변, 근거): 답변 끝에 코드로 덧붙일 글."""
        self.llm, self.registry = llm, registry
        self.cfg = cfg or ChatConfig()
        self.checker: OutputChecker = checker or SolicitationChecker()
        self._system, self._finisher = system, finisher
        g = StateGraph(State, context_schema=RunContext)
        g.add_node("prepare", self._prepare)
        g.add_node("agent", self._agent)
        g.add_node("tools", self._tools)
        g.add_node("finalize", self._finalize)
        g.add_edge(START, "prepare")
        g.add_edge("prepare", "agent")
        g.add_conditional_edges("agent", self._route, ["agent", "tools", "finalize"])
        g.add_edge("tools", "agent")
        g.add_edge("finalize", END)
        self._graph = g.compile()

    def system_prompt(self, bot: str) -> str:
        return self._system or prompts.system(bot)

    # ── 공개 함수 ───────────────────────────────────────────────────────
    def run(self, ctx: ServerContext, messages: list[dict], chunks: list[Chunk] | None = None, recorder=None):
        for ev in self.stream(ctx, messages, chunks, recorder):
            if ev["type"] == "final":
                return ev["result"]
        raise AssertionError("final 이벤트 없이 끝남")

    def stream(
        self,
        ctx: ServerContext,
        messages: list[dict],
        chunks: list[Chunk] | None = None,
        recorder: Recorder | None = None,
    ) -> Iterator[dict]:
        """이벤트를 순서대로 낸다.

        {"type":"tool","name"} · {"type":"delta","text"} · {"type":"reset"}(지금까지 보낸 delta 를 지울 것)
        · {"type":"final","result": AgentResult}. 화면의 최종 답은 final 의 answer 다.
        """
        rec = recorder or Recorder(self.cfg.preview_chars)
        kept = None if chunks is None else list(chunks)[: self.cfg.budget.max_chunks]
        run = RunContext(ctx, rec, messages, kept, self.system_prompt(ctx.bot))
        state: dict = {}
        for mode, data in self._graph.stream(
            {"messages": []},
            {"recursion_limit": 2 * self.cfg.max_iterations + 10},
            context=run,
            stream_mode=["custom", "values"],
        ):
            if mode == "custom":
                yield data
            else:
                state = data
        result = AgentResult(state["answer"], state["iteration"], state["force"], state["check"], rec)
        yield {"type": "final", "result": result}

    # ── 하위 클래스가 바꾸는 자리 (DocAgent) ────────────────────────────
    def _stream_text(self, run: RunContext, kind: str) -> bool:
        """이 호출의 글을 화면에 바로 보낼지."""
        return True

    def _on_tool_output(self, run: RunContext, output: dict, room: int) -> dict:
        """모델에 주기 전에 도구 출력을 고친다."""
        return output

    def _compose(self, run: RunContext, messages: list[dict], question: str, turn: ToolTurn):
        """출력 검사 전에 최종 답변을 다시 쓸 기회. (메시지, 최종 응답)을 돌려준다."""
        return messages, turn

    # ── 노드 ────────────────────────────────────────────────────────────
    def _prepare(self, state: State, runtime: Runtime[RunContext]) -> dict:
        run, t = runtime.context, time.monotonic()
        question, messages = assemble(run.system, run.messages, run.chunks, self.cfg.budget)
        ev = run.recorder.evidence
        ev.question, ev.chunks = question, list(run.chunks or [])
        run.recorder.step(
            "prepare",
            t,
            question=run.recorder.preview(question),
            history_messages=len(messages) - 1,
            chunks=len(run.chunks or []),
        )
        return {
            "messages": messages,
            "question": question,
            "iteration": 0,
            "force": False,
            "tool_tokens_left": self.cfg.budget.tool_result_tokens,
        }

    def _call(self, run: RunContext, messages: list[dict], *, allow_tools: bool, kind: str) -> ToolTurn:
        rec, t = run.recorder, time.monotonic()
        write = get_stream_writer()
        gate = SentenceGate(lambda s: write({"type": "delta", "text": s}))
        show = self._stream_text(run, kind)
        info: dict[str, Any] = {"messages": len(messages), "allow_tools": allow_tools}
        try:
            turn = self.llm.chat_with_tools(
                None,
                run.system,
                messages,
                self.registry.definitions(run.server.bot),
                dict(self.cfg.options),
                allow_tools=allow_tools,
                on_text=gate.feed if show else None,
            )
        except LLMError as e:
            rec.step(kind, t, error=f"{e.kind}: {e}", **info)
            raise
        rec.usage.add(turn.usage)
        rec.step(
            kind,
            t,
            stop_reason=turn.stop_reason,
            text=rec.preview(turn.text),
            tool_calls=[c.name for c in turn.tool_calls],
            usage=vars(turn.usage),
            **info,
        )
        if turn.tool_calls and allow_tools:
            if gate.sent:
                write({"type": "reset"})  # 도구 호출 앞의 짧은 말은 최종 답변이 아니다
        else:
            gate.flush()
        return turn

    def _agent(self, state: State, runtime: Runtime[RunContext]) -> dict:
        force = state["force"]
        turn = self._call(runtime.context, state["messages"], allow_tools=not force, kind="agent")
        if force:
            if not turn.text:
                raise LLMError("empty", "모델이 최종 답변을 만들지 못했습니다.")
            return {"turn": turn}
        if not turn.tool_calls and not turn.text:
            # 답도 도구 호출도 없는 응답 → 도구 없이 한 번 더
            nudge = {"role": "user", "content": prompts.force_final(state["question"])}
            return {"turn": turn, "force": True, "messages": [nudge], "iteration": state["iteration"] + 1}
        out: dict = {"turn": turn, "iteration": state["iteration"] + 1}
        if turn.tool_calls:
            out["messages"] = [{"role": "assistant", "content": turn.assistant_content()}]
        return out

    @staticmethod
    def _route(state: State) -> str:
        turn = state["turn"]
        if turn.tool_calls and not state["force"]:
            return "tools"
        return "finalize" if turn.text else "agent"

    def _tools(self, state: State, runtime: Runtime[RunContext]) -> dict:
        run, turn = runtime.context, state["turn"]
        rec, write = run.recorder, get_stream_writer()
        left, blocks = state["tool_tokens_left"], []
        for call in turn.tool_calls:
            if turn.stop_reason == "max_tokens":
                call.error = "응답이 길이 한도에서 잘려 도구를 실행하지 않았습니다"
            write({"type": "tool", "name": call.name})
            t = time.monotonic()
            output = execute(self.registry, run.server, call)
            if "error" not in output:
                output = self._on_tool_output(run, output, max(left, 0))
            result = fit_result(output, max(left, 0))
            left -= estimate_tokens(result.content)
            rec.evidence.tool_results.append({"tool": call.name, "content": result.content})
            record = {
                "name": call.name,
                "args": mask_obj(call.input),
                "ok": result.ok,
                "result_preview": rec.preview(result.content),
            }
            rec.tool_calls.append(record)
            rec.step("tool", t, **record)
            if result.ok:
                cite = {"type": "tool", "tool": call.name, "source": result.output["source"]}
                rec.citations.append(cite | {"asof": result.output["asof"], "output": result.output})
            block = {"type": "tool_result", "tool_use_id": call.id, "content": result.content}
            blocks.append(block if result.ok else block | {"is_error": True})
        force = state["iteration"] >= self.cfg.max_iterations
        if force:
            blocks.append({"type": "text", "text": prompts.force_final(state["question"])})
        return {"messages": [{"role": "user", "content": blocks}], "tool_tokens_left": left, "force": force}

    def _finalize(self, state: State, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        rec, write = run.recorder, get_stream_writer()
        messages, turn = self._compose(run, state["messages"], state["question"], state["turn"])

        def check(text: str) -> CheckResult:
            t = time.monotonic()
            r = self.checker.check(text, rec.evidence)
            rec.step("check", t, ok=r.ok, violations=r.violations)
            return r

        status, first = "ok", check(turn.text)
        if not first.ok:
            write({"type": "reset"})
            prev = turn.text if turn.tool_calls else turn.assistant_content()
            retry = [
                {"role": "assistant", "content": prev},
                {"role": "user", "content": prompts.regenerate(first.violations, state["question"])},
            ]
            try:
                turn = self._call(run, messages + retry, allow_tools=False, kind="regenerate")
                second = check(turn.text) if turn.text else first
                passed, safe = second.ok, second.safe_answer
            except LLMError:
                passed, safe = False, first.safe_answer  # 위반 답변을 내보내지 않는 것이 우선 (오류는 trace 에 남는다)
            if not passed:
                write({"type": "reset"})
                write({"type": "delta", "text": safe})
                rec.citations = [c for c in rec.citations if c["type"] != "doc"]
                return {"answer": safe, "check": "blocked"}
            status = "regenerated"
        answer = turn.text
        if turn.stop_reason == "max_tokens":
            answer += TRUNCATED_NOTE
            write({"type": "delta", "text": TRUNCATED_NOTE})
        rec.citations += doc_citations(answer, rec.evidence.chunks)
        extra = self._finisher(answer, rec.evidence) if self._finisher else ""
        if extra:
            answer += extra
            write({"type": "delta", "text": extra})
        return {"answer": answer, "check": status}
