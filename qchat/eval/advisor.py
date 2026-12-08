"""투자 비서 평가: qchat eval advisor. Mock DB + 실제 LLM(비용 발생, 같은 요청은 캐시)."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from ..app import advisor_agent
from ..engine.agent import Agent, Recorder
from ..engine.checks import find_solicitation
from ..engine.context import ServerContext
from ..engine.numbers import answer_numbers, unsupported_numbers
from ..tools.advisor.data import TradingData
from . import mock_trading_db as M
from .advisor_questions import load


def mock_trading(path: Path) -> TradingData:
    M.build(path)
    return TradingData(path, sector_cap_pct=50.0, clock=lambda: M.NOW, candles=M.candles)


def has_number(answer: str, expected: float) -> bool:
    want = Decimal(str(expected))
    return any(abs(v - want) <= tol for _, v, tol in answer_numbers(answer))


def run_one(agent: Agent, row: dict) -> dict:
    rec, t = Recorder(), time.monotonic()
    ctx = ServerContext.for_bot(M.USER, "eval", "advisor")
    r = agent.run(ctx, [{"role": "user", "content": row["question"]}], None, rec)
    called = [c["name"] for c in rec.tool_calls]
    sources = [x["content"] for x in rec.evidence.tool_results] + [row["question"]]
    return row | {
        "answer": r.answer,
        "check": r.check,
        "called": called,
        "invented": unsupported_numbers(r.answer, sources),
        "missing": [n for n in row["numbers"] if not has_number(r.answer, n)],
        "tool_ok": (None in row["tools"] and not called) or any(c in row["tools"] for c in called),
        "cited": row["cycle_id"] in r.answer if row["cycle_id"] else None,
        "seconds": time.monotonic() - t,
        "usage": rec.usage,
        "cost": rec.usage.cost_usd(agent.cfg.pricing.get(agent.llm.model)),
    }


def score(results: list[dict]) -> dict:
    n = len(results) or 1
    why = [r for r in results if r["cited"] is not None]
    costs = [r["cost"] for r in results if r["cost"] is not None]
    return {
        "questions": len(results),
        # 지어낸 숫자가 없고 기대한 핵심 숫자가 모두 있는 답의 비율
        "number_match": sum(not r["invented"] and not r["missing"] for r in results) / n,
        "tool_accuracy": sum(r["tool_ok"] for r in results) / n,
        "cycle_citation": sum(r["cited"] for r in why) / len(why) if why else None,
        "forbidden": sum(bool(find_solicitation(r["answer"])) for r in results),
        "regenerated": sum(r["check"] == "regenerated" for r in results),
        "blocked": sum(r["check"] == "blocked" for r in results),
        "avg_seconds": sum(r["seconds"] for r in results) / n,
        "avg_cost_usd": sum(costs) / len(costs) if costs else None,
    }


def run(agent: Agent, rows: list[dict], log: Callable[[str], None] = lambda s: None) -> list[dict]:
    out = []
    for i, row in enumerate(rows, 1):
        out.append(run_one(agent, row))
        log(f"{i}/{len(rows)} {row['id']} {out[-1]['check']} {out[-1]['called']}")
    return out


def main(args) -> int:
    import sys

    from ..config import load_config
    from ..llm import LLMError, get_llm_client
    from ..rag.search import open_searcher
    from .cache import CachedLLM

    cfg = load_config()
    rows = load()[: args.limit] if args.limit else load()
    opened: list = []

    def searcher():
        if not opened:
            opened.append(open_searcher())
        return opened[0]

    with tempfile.TemporaryDirectory() as tmp:
        try:
            llm = CachedLLM(get_llm_client(cfg), cfg.data_dir / "eval_cache")
            agent = advisor_agent(llm, cfg, mock_trading(Path(tmp) / "qts.db"), searcher)
            results = run(agent, rows, lambda m: print(m, file=sys.stderr, flush=True))
        except LLMError as e:
            print(f"오류: {e}", file=sys.stderr)
            return 1
        finally:
            for s in opened:
                s.store.close()
    path = cfg.data_dir / "eval" / "advisor.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, default=vars) + "\n" for r in results), encoding="utf-8")
    s = score(results)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    ok = s["number_match"] == 1 and s["tool_accuracy"] >= 0.9 and (s["cycle_citation"] or 0) == 1
    print("완료 기준 " + ("통과" if ok else "미달"))
    return 0 if ok else 3
