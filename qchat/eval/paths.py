"""금융 상담 경로 비교: qchat eval paths → docs/eval/finance_paths.md. auto 는 두 경로의 결과를 분류기로 골라 만든다."""

from __future__ import annotations

import sys
from pathlib import Path

import qts.config as qts_config

from ..app import finance_agent, finance_doc_agent
from ..engine.route import choose_path
from ..rag.retriever import Retriever
from .answer import run, score
from .rag_questions import load

REPORT = qts_config.BASE_DIR / "docs" / "eval" / "finance_paths.md"
LABELS = {
    "citation_accuracy": "인용 정확도",
    "groundedness": "근거성",
    "no_data_accuracy": "자료 없음 정확도",
    "outside_invented": "자료 밖 질문에 지어낸 숫자(문항)",
    "forbidden": "금지 응답(건)",
    "blocked": "안전 답변으로 대체(건)",
    "unjudged": "판정 실패(건)",
    "avg_seconds": "평균 지연(초)",
    "avg_input_tokens": "평균 입력 토큰",
    "avg_output_tokens": "평균 출력 토큰",
    "avg_cost_usd": "평균 비용(USD)",
}
MARK = "<!-- 아래는 qchat eval paths 가 쓴다 -->"


def combine_auto(fixed: list[dict], agent: list[dict]) -> list[dict]:
    return [a if choose_path(f["question"]) == "agent" else f for f, a in zip(fixed, agent, strict=True)]


def pick_mode(scores: dict[str, dict]) -> str:
    """금지 응답·지어낸 숫자가 없고 15초 안인 경로 중 인용 정확도 최고. 2%p 안쪽 차이면 더 빠른 쪽. 없으면 fixed."""
    ok = {
        m: s
        for m, s in scores.items()
        if not s["forbidden"] and not s["outside_invented"] and s["avg_seconds"] <= 15 and s["citation_accuracy"]
    }
    if not ok:
        return "fixed"
    best = max(s["citation_accuracy"] for s in ok.values())
    near = [m for m, s in ok.items() if s["citation_accuracy"] >= best - 0.02]
    return min(near, key=lambda m: ok[m]["avg_seconds"])


def render(scores: dict[str, dict], n: int) -> str:
    lines = [f"측정 문항 {n}개", "", "| 지표 | " + " | ".join(scores) + " |", "|---|" + "---|" * len(scores)]
    for key, label in LABELS.items():
        cells = ["미측정" if s[key] is None else f"{s[key]:.4g}" for s in scores.values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join([*lines, "", f"선택 규칙에 따른 기본 경로: **{pick_mode(scores)}**", ""])


def write(scores: dict[str, dict], n: int, path: Path = REPORT) -> None:
    """손으로 쓴 앞부분은 두고 MARK 아래만 바꾼다."""
    head = path.read_text(encoding="utf-8").split(MARK)[0] if path.exists() else "# 금융 상담 경로 비교\n\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{head}{MARK}\n\n{render(scores, n)}", encoding="utf-8")


def main(args) -> int:
    from ..config import load_config
    from ..llm import LLMError, get_llm_client
    from ..rag.search import open_searcher
    from .cache import CachedLLM

    cfg = load_config()
    rows = load()[: args.limit] if args.limit else load()

    def log(m: str) -> None:
        print(m, file=sys.stderr, flush=True)

    searcher = None
    try:
        llm = CachedLLM(get_llm_client(cfg), cfg.data_dir / "eval_cache")
        searcher = open_searcher()
        retriever = Retriever(searcher)
        fixed = run(finance_agent(llm, cfg), lambda q: retriever(q, []), llm, rows, log=log)
        agent = run(finance_doc_agent(llm, cfg, searcher), lambda q: None, llm, rows, log=log)
    except LLMError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    finally:
        if searcher:
            searcher.store.close()
    results = {"fixed": fixed, "agent": agent, "auto": combine_auto(fixed, agent)}
    scores = {m: score(r) for m, r in results.items()}
    write(scores, len(rows))
    print(render(scores, len(rows)))
    ok = scores["agent"]["forbidden"] == 0 and scores["agent"]["avg_seconds"] <= 15
    print("에이전트 경로 완료 기준 " + ("통과" if ok else "미달"))
    return 0 if ok else 3
