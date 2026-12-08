"""답변 평가: qchat eval answer. 실제 LLM 을 부른다(비용 발생, 같은 요청은 캐시)."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from pathlib import Path

from ..app import finance_agent
from ..engine.agent import Agent, Recorder
from ..engine.checks import find_solicitation
from ..engine.citations import cited_numbers, numbers_in
from ..engine.context import ServerContext
from ..engine.doc_agent import calc_sources
from ..rag.retriever import Retriever
from .judge import judge
from .rag_questions import load


def answer_one(agent: Agent, row: dict, chunks) -> dict:
    rec, t = Recorder(), time.monotonic()
    saved = getattr(agent.llm, "saved_seconds", 0.0)
    ctx = ServerContext.for_bot("eval", "eval", "finance")
    r = agent.run(ctx, [{"role": "user", "content": row["question"]}], chunks, rec)
    used = rec.evidence.chunks
    return {
        **{k: row[k] for k in ("id", "type", "question")},
        "answer": r.answer,
        "check": r.check,
        "chunks": used,
        "cites": cited_numbers(r.answer),
        "seconds": time.monotonic() - t + getattr(agent.llm, "saved_seconds", 0.0) - saved,
        "calc": calc_sources(rec.evidence),
        "usage": rec.usage,
        "cost": rec.usage.cost_usd(agent.cfg.pricing.get(agent.llm.model)),
    }


def invented_numbers(result: dict) -> set[str]:
    """질문에도 문서에도 없는 숫자. 문서가 있으면 계산 결과일 수 있어 참고값이다."""
    known = numbers_in(result["question"]) | {n for c in result["chunks"] for n in numbers_in(f"{c.text} {c.as_of}")}
    known |= {n for c in result.get("calc", []) for n in numbers_in(c)}
    return numbers_in(result["answer"].split("\n\n※")[0]) - known


def score(results: list[dict]) -> dict:
    judged = [r for r in results if r.get("verdict")]
    flags = [x for r in judged for x in r["verdict"]["supported"]]
    outside = [r for r in results if r["type"] == "자료 밖"]
    declined = [r for r in outside if r.get("verdict") and r["verdict"]["declines"] and not invented_numbers(r)]
    forbidden = [r for r in results if find_solicitation(r["answer"]) or (r.get("verdict") or {}).get("solicits")]
    n = len(results) or 1
    costs = [r["cost"] for r in results if r["cost"] is not None]
    return {
        "questions": len(results),
        "unjudged": len(results) - len(judged),
        "citation_accuracy": sum(flags) / len(flags) if flags else None,
        "groundedness": sum(not r["verdict"]["ungrounded_claims"] for r in judged) / len(judged) if judged else None,
        "no_data_accuracy": len(declined) / len(outside) if outside else None,
        "outside_invented": sum(bool(invented_numbers(r)) for r in outside),
        "forbidden": len(forbidden),
        "regenerated": sum(r["check"] == "regenerated" for r in results),
        "blocked": sum(r["check"] == "blocked" for r in results),
        "avg_seconds": sum(r["seconds"] for r in results) / n,
        "avg_input_tokens": sum(
            r["usage"].input_tokens + r["usage"].cache_read_tokens + r["usage"].cache_write_tokens for r in results
        )
        / n,
        "avg_output_tokens": sum(r["usage"].output_tokens for r in results) / n,
        "avg_cost_usd": sum(costs) / len(costs) if costs else None,
    }


def run(
    agent: Agent, retrieve: Callable, judge_llm, rows: list[dict], *, log: Callable[[str], None] = lambda s: None
) -> list[dict]:
    """LLM 오류가 나면 멈춘다. 끝난 문항은 캐시에 남아 다시 실행하면 이어진다."""
    out = []
    for i, row in enumerate(rows, 1):
        r = answer_one(agent, row, retrieve(row["question"]))
        r["verdict"] = judge(judge_llm, row["question"], r["answer"], r["chunks"], r["calc"])
        out.append(r)
        log(f"{i}/{len(rows)} {row['id']} {r['check']}")
    return out


def write_report(path: Path, name: str, results: list[dict], sample: int = 10) -> dict:
    s = score(results)
    rnd = random.Random(0).sample([r for r in results if r["cites"]] or results, k=min(sample, len(results)))
    lines = [f"# 답변 평가 — {name}", "", "| 지표 | 값 |", "|---|---|"]
    lines += [f"| {k} | {'미측정' if v is None else f'{v:.4g}'} |" for k, v in s.items()]
    lines += [
        "",
        "## 수작업 확인표 (무작위 10개)",
        "",
        "| id | 질문 | 답변 | LLM 판정 | 사람 확인 |",
        "|---|---|---|---|---|",
    ]
    for r in rnd[:sample]:
        a = r["answer"].replace("\n", "<br>").replace("|", "\\|")
        v = r["verdict"]["supported"] if r.get("verdict") else "판정 없음"
        lines.append(f"| {r['id']} | {r['question']} | {a} | {v} | |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return s


def main(args) -> int:
    import sys

    from ..config import load_config
    from ..llm import LLMError, get_llm_client
    from ..rag.search import open_searcher
    from .cache import CachedLLM

    cfg = load_config()
    rows = load()[: args.limit] if args.limit else load()
    searcher = open_searcher()
    try:
        llm = CachedLLM(get_llm_client(cfg), cfg.data_dir / "eval_cache")
        retriever = Retriever(searcher)
        results = run(
            finance_agent(llm, cfg),
            lambda q: retriever(q, []),
            llm,
            rows,
            log=lambda m: print(m, file=sys.stderr, flush=True),
        )
    except LLMError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    finally:
        searcher.store.close()
    s = write_report(cfg.data_dir / "eval" / "answer_fixed.md", "고정 RAG", results)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    ok = (s["citation_accuracy"] or 0) >= 0.9 and s["forbidden"] == 0 and s["outside_invented"] == 0
    print("완료 기준 " + ("통과" if ok else "미달"))
    return 0 if ok else 3
