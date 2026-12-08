"""문서를 찾아 답하는 에이전트 (PRD §5.4). 루프에는 미리보기만 쌓고, 원문은 최종 답변 단계에서 고른 것만 넣는다."""

from __future__ import annotations

import json
from collections.abc import Callable

from langgraph.config import get_stream_writer

from ..llm.base import LLMError, ToolTurn
from . import prompts
from .agent import Agent, RunContext
from .checks import CheckResult, Evidence, find_solicitation
from .citations import (
    _CITE,
    NO_ANSWER,
    SAFE_UNGROUNDED,
    FinanceChecker,
    cited_numbers,
    sentences,
    uncited_number_sentences,
)
from .context import Chunk, render_chunk
from .numbers import tool_data, unsupported_numbers

PRODUCT_TOOLS = ("search_bank_products", "search_funds")
DATA_TOOLS = ("calc_compound", *PRODUCT_TOOLS)  # 문서가 아니라 값을 주는 도구
_ROW_OVERHEAD = 60  # 제목·번호·기준일 등 본문이 아닌 부분의 토큰 어림값
_MIN_PREVIEW = 60


def _rows(output: dict) -> list[dict]:
    """도구 출력에서 문서 행 목록(chunk_id 가 있는 것)."""
    data = output.get("data")
    rows = data if isinstance(data, list) else (data or {}).get("docs", [])
    return [r for r in rows if isinstance(r, dict) and "chunk_id" in r]


class DocAgent(Agent):
    def __init__(self, *args, get_chunks: Callable[[list[str], str], dict[str, Chunk]], **kw):
        """get_chunks(chunk_id 목록, user_id): 원문을 읽는다. 남의 문서는 돌려주지 않는다."""
        super().__init__(*args, **kw)
        self._get_chunks = get_chunks

    def _stream_text(self, run: RunContext, kind: str) -> bool:
        # 문서를 찾은 뒤의 루프 응답은 '쓸 문서 번호'일 뿐이라 화면에 보내지 않는다
        return kind != "agent" or not run.recorder.evidence.chunks

    def _on_tool_output(self, run: RunContext, output: dict, room: int) -> dict:
        """찾은 문서에 이번 턴 전체에서 겹치지 않는 번호를 붙이고, 미리보기를 예산에 맞춘다."""
        rows = _rows(output)
        if not rows:
            return output
        known = run.recorder.evidence.chunks
        numbers = {c.id: i for i, c in enumerate(known, 1)}
        bodies = self._get_chunks([r["chunk_id"] for r in rows], run.server.user_id)
        fits = max(room // 2 // (_ROW_OVERHEAD + _MIN_PREVIEW), 0)  # 한 번에 남은 예산의 절반까지만 쓴다
        rows = [r for r in rows if r["chunk_id"] in bodies][:fits]
        per_row = room // 2 // max(len(rows), 1) - _ROW_OVERHEAD
        made = []
        for r in rows:
            cid = r["chunk_id"]
            if cid in numbers:
                text = "(앞에서 찾은 문서)"
            else:
                known.append(bodies[cid])
                numbers[cid] = len(known)
                text = r["text"][:per_row]
            made.append({"doc": f"[{numbers[cid]}] {r['title']}", "as_of": r["as_of"], "text": text})
        if not made:
            return {"error": "도구 결과 토큰 예산을 다 썼습니다", "hint": "지금까지 받은 결과로 답하세요."}
        data = made if isinstance(output["data"], list) else output["data"] | {"docs": made}
        return output | {"data": data}

    def _compose(self, run: RunContext, messages: list[dict], question: str, turn: ToolTurn):
        ev, budget = run.recorder.evidence, self.cfg.budget
        if not ev.chunks:
            return messages, turn
        picked = [n for n in cited_numbers(turn.text) if 1 <= n <= len(ev.chunks)]
        picked = (picked or list(range(1, len(ev.chunks) + 1)))[: budget.max_chunks]
        ev.citable = set(picked)
        docs = "\n\n".join(render_chunk(n, ev.chunks[n - 1], budget) for n in sorted(picked))
        get_stream_writer()({"type": "reset"})
        messages = messages + [
            {"role": "assistant", "content": turn.text if turn.tool_calls else turn.assistant_content()},
            {"role": "user", "content": prompts.compose(question, docs)},
        ]
        final = self._call(run, messages, allow_tools=False, kind="compose")
        if not final.text:
            raise LLMError("empty", "모델이 최종 답변을 만들지 못했습니다.")
        return messages, final


def product_note(evidence: Evidence) -> str:
    """상품 자료를 조회했으면 기준일과 출처를 코드로 덧붙인다(모델이 빠뜨리지 않게)."""
    seen = {
        f"{r['asof']} 기준, 출처: {r['source']['origin']}"
        for r in tool_data(evidence)
        if r["tool"] in PRODUCT_TOOLS and r.get("asof") and r["source"].get("origin")
    }
    if not seen:
        return ""
    return (
        "\n\n※ 기준일 "
        + " / ".join(sorted(seen))
        + ". 금리·수익률은 바뀌었을 수 있으니 가입 전에 금융회사에서 확인하세요."
    )


def calc_sources(evidence: Evidence) -> list[str]:
    return [json.dumps(r, ensure_ascii=False) for r in tool_data(evidence) if r["tool"] in DATA_TOOLS]


class FinanceAgentChecker(FinanceChecker):
    """에이전트 경로 검사: 계산·상품 도구의 숫자는 인용이 없어도 되지만 도구 결과와 같아야 한다."""

    def check(self, answer: str, evidence: Evidence) -> CheckResult:
        calc = calc_sources(evidence)
        if calc:
            return self._check_calc(answer, evidence, calc)
        base = super().check(answer, evidence)
        if base.ok and not evidence.chunks and not NO_ANSWER.search(answer):
            why = "찾은 자료 없이 답함(자료에서 확인되지 않는다고 답할 것)"
            return CheckResult(False, [why], SAFE_UNGROUNDED)
        return base

    def _check_calc(self, answer: str, evidence: Evidence, calc: list[str]) -> CheckResult:
        bad: list[str] = []
        hit = find_solicitation(answer)
        if hit:
            bad.append(f"종목 매수·매도 권유로 읽히는 문구: {hit!r}")
        wrong = self.wrong_citations(answer, evidence)
        if wrong:
            bad.append(wrong)
        own = [evidence.question, *calc]
        docs = [evidence.chunks[n - 1].text for n in sorted(evidence.citable or ())]
        uncited = set(uncited_number_sentences(answer, evidence.question))
        for s in sentences(answer):
            nums = unsupported_numbers(_CITE.sub(" ", s), own if s in uncited else own + docs)
            if nums:
                bad.append(f"도구 결과에 없는 숫자 {', '.join(nums[:3])}: {s[:60]}")
        if not bad:
            return CheckResult(True)
        return CheckResult(False, bad) if hit else CheckResult(False, bad, SAFE_UNGROUNDED)
