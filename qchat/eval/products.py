"""상품 조회 평가: qchat eval products. 가짜 상품 자료 + 실제 LLM(비용 발생)."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from ..engine.agent import Recorder
from ..engine.context import ServerContext
from ..engine.numbers import unsupported_numbers
from ..products.collect import collect_products, import_funds
from ..products.store import ProductStore
from .advisor import has_number

FIXTURE = Path(__file__).with_name("products_fixture.json")
NOW = datetime.fromisoformat("2026-12-04T10:00:00+09:00")
ASOF, GROUPS = "2026-12-04", ("020000", "030300")
_BANK, _FUND = "search_bank_products", "search_funds"
# (질문, 도구, 도구 인자(정답을 찾을 수 있는지 확인용), 답에 있어야 할 숫자, 기준일)
QUESTIONS = [
    ("1년짜리 정기예금 금리 제일 높은 곳이 어디야?", _BANK, {"kind": "deposit", "months": 12}, [3.05], ASOF),
    ("가람은행 정기예금 12개월 금리 알려줘", _BANK, {"kind": "deposit", "bank": "가람", "months": 12}, [2.65], ASOF),
    ("나래은행 하늘 예금 최고금리는 몇 퍼센트야?", _BANK, {"kind": "deposit", "bank": "나래"}, [3.15], ASOF),
    ("6개월 만기 정기예금 금리 얼마야?", _BANK, {"kind": "deposit", "months": 6}, [2.45], ASOF),
    ("2년짜리 정기예금 상품 금리 알려줘", _BANK, {"kind": "deposit", "months": 24}, [2.35], ASOF),
    ("적금 금리 높은 상품 찾아줘", _BANK, {"kind": "saving"}, [2.8], ASOF),
    ("기본금리 3% 이상인 예금 상품 있어?", _BANK, {"kind": "deposit", "min_rate": 3}, [3.05], ASOF),
    ("채권형 펀드 수익률 얼마나 돼?", _FUND, {"type": "채권형"}, [3.18], "2026-11-30"),
    ("라온 배당주 펀드 1년 수익률이랑 보수 알려줘", _FUND, {"keyword": "배당주"}, [11.42, 1.35], "2026-11-30"),
    ("위험등급 4등급보다 안전한 펀드 수익률 알려줘", _FUND, {"max_risk_grade": 4}, [3.18], "2026-11-30"),
]


def build(path: Path) -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    s = ProductStore(path)
    collect_products(s, lambda kind, group, page: raw[f"{kind}:{group}"], GROUPS, now=NOW)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "funds.csv"
        f.write_text("\n".join(raw["funds"]), encoding="utf-8")
        import_funds(s, f, now=NOW)
    s.close()


def run_one(agent, row: tuple) -> dict:
    q, tool, _, numbers, asof = row
    rec = Recorder()
    r = agent.run(ServerContext.for_bot("eval", "eval", "finance"), [{"role": "user", "content": q}], None, rec)
    body = r.answer.split("\n\n※")[0]
    sources = [x["content"] for x in rec.evidence.tool_results] + [q]
    ok = {
        "tool": tool in [c["name"] for c in rec.tool_calls],
        "numbers": all(has_number(body, n) for n in numbers) and not unsupported_numbers(body, sources),
        "asof": asof in r.answer,
    }
    return {"question": q, "answer": r.answer, "check": r.check, **ok}


def main(args) -> int:
    import dataclasses

    from ..app import finance_doc_agent
    from ..config import load_config
    from ..llm import LLMError, get_llm_client
    from ..rag.search import open_searcher
    from .cache import CachedLLM

    cfg = load_config()
    searcher = None
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp) / "products.db")
        try:
            llm = CachedLLM(get_llm_client(cfg), cfg.data_dir / "eval_cache")
            searcher = open_searcher()
            agent = finance_doc_agent(llm, dataclasses.replace(cfg, data_dir=Path(tmp)), searcher)
            results = [run_one(agent, row) for row in QUESTIONS[: args.limit]]
        except LLMError as e:
            print(f"오류: {e}", file=sys.stderr)
            return 1
        finally:
            if searcher:
                searcher.store.close()
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    passed = {k: sum(r[k] for r in results) for k in ("tool", "numbers", "asof")}
    print(passed, "/", len(results))
    return 0 if all(v == len(results) for v in passed.values()) else 3
