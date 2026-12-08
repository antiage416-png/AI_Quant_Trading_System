"""search_docs — 금융 문서 검색 도구. 두 봇이 같이 쓴다. 남의 문서는 나오지 않는다(user_id 는 서버 주입)."""

from __future__ import annotations

from ..engine.context import ServerContext
from ..engine.tools import Tool

MAX_K = 8


def doc_rows(hits: list, preview_chars: int) -> tuple[list[dict], str]:
    """(모델에 보일 문서 행, 가장 최근 기준일). 원문 대신 앞부분만 보인다."""
    rows = [
        {
            "n": i,
            "chunk_id": h.chunk_id,
            "title": f"{h.title} > {h.section_path}" if h.section_path else h.title,
            "as_of": h.as_of,
            "text": h.body[:preview_chars],
        }
        for i, h in enumerate(hits, 1)
    ]
    return rows, max((h.as_of for h in hits if h.as_of not in ("", "unknown")), default="")


def search_docs_tool(get_searcher, bots, preview_chars: int = 400) -> Tool:
    def search_docs(ctx: ServerContext, query: str, k: int = 4) -> dict:
        hits = get_searcher().search(query, k, owner=ctx.user_id)
        rows, asof = doc_rows(hits, preview_chars)
        found = f"문서 {len(rows)}개를 찾았습니다." if rows else "관련 문서를 찾지 못했습니다."
        return {"data": rows, "summary": found, "source": {"tool": "search_docs"}, "asof": asof}

    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "찾을 용어나 질문"},
            "k": {"type": "integer", "minimum": 1, "maximum": MAX_K, "description": "가져올 문서 수(기본 4)"},
        },
        "required": ["query"],
    }
    text = "금융 용어·제도·세금을 설명하는 문서를 찾는다. 용어 뜻이나 일반 금융 지식이 필요할 때 쓴다."
    return Tool("search_docs", text, schema, search_docs, frozenset(bots))
