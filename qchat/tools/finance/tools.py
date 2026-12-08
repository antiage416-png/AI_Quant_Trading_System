"""금융 상담 도구: glossary_lookup, calc_compound (search_docs 는 tools/docs.py)."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, localcontext

from ...engine.context import ServerContext
from ...engine.tools import Tool, ToolInputError
from ..docs import doc_rows

GLOSSARY_K = 3
_FINANCE = frozenset({"finance"})


def _mentions(names: list[str], text: str) -> bool:
    flat = re.sub(r"\s+", "", text).lower()
    return any(re.sub(r"\s+", "", n).lower() in flat for n in names)


def glossary_tool(get_searcher, preview_chars: int = 400) -> Tool:
    def glossary_lookup(ctx: ServerContext, term: str) -> dict:
        s = get_searcher()
        names = s.syn.group_of(term) or [term.strip()]
        query = f"{term} ({', '.join(n for n in names if n != term)})" if len(names) > 1 else f"{term}이란"
        hits = [h for h in s.search(query, owner=ctx.user_id) if _mentions(names, f"{h.section_path} {h.body}")]
        # 제목에 용어가 있는 절(정의)이 먼저 — sorted 는 같은 조건에서 검색 순서를 지킨다
        hits = sorted(hits, key=lambda h: not _mentions(names, h.section_path))[:GLOSSARY_K]
        rows, asof = doc_rows(hits, preview_chars)
        summary = f"{term}: 정의 문서 {len(rows)}개." if rows else f"{term}: 정의한 문서를 찾지 못했습니다."
        data = {"term": term, "names": names, "docs": rows}
        return {"data": data, "summary": summary, "source": {"tool": "glossary_lookup"}, "asof": asof}

    schema = {
        "type": "object",
        "properties": {
            "term": {"type": "string", "minLength": 1, "maxLength": 50, "description": "용어 하나(예: PER, 배당락일)"}
        },
        "required": ["term"],
    }
    text = "금융 용어 하나의 다른 이름(동의어)과 정의 문서를 찾는다. 용어 여러 개는 하나씩 부른다."
    return Tool("glossary_lookup", text, schema, glossary_lookup, _FINANCE)


def compound(principal, rate, years, monthly=0) -> dict:
    """연복리. 적립금은 매월 말에 넣고 월 이율은 (1+연이율)^(1/12)-1 이다. 세금·수수료는 빼지 않는다."""
    p, r, y, m = (Decimal(str(x)) for x in (principal, rate, years, monthly))
    months = int((y * 12).to_integral_value(ROUND_HALF_UP))
    with localcontext() as c:
        c.prec = 40
        i = (1 + r / 100) ** (Decimal(1) / 12) - 1
        growth = (1 + i) ** months
        final = p * growth + m * (Decimal(months) if i == 0 else (growth - 1) / i)
    paid = p + m * months

    def won(x: Decimal) -> int:
        return int(x.to_integral_value(ROUND_HALF_UP))

    out = {"principal": won(p), "annual_rate_pct": float(r), "months": months, "monthly_deposit": won(m)}
    out |= {"total_paid": won(paid), "final_amount": won(final), "interest": won(final) - won(paid)}
    return out | {"return_pct": float(((final / paid - 1) * 100).quantize(Decimal("0.01")))}


def calc_compound(ctx: ServerContext, principal: float, rate: float, years: float, monthly: float = 0) -> dict:
    if principal + monthly <= 0:
        raise ToolInputError("principal 과 monthly 중 하나는 0보다 커야 합니다")
    d = compound(principal, rate, years, monthly)
    d["assumption"] = "연복리, 적립금은 매월 말 납입, 세금·수수료 제외, 수익률이 일정하다는 가정"
    summary = (
        f"총 납입 {d['total_paid']:,}원 → 만기 {d['final_amount']:,}원 "
        f"(이자 {d['interest']:,}원, 납입액 대비 {d['return_pct']}%)"
    )
    return {"data": d, "summary": summary, "source": {"tool": "calc_compound"}, "asof": ""}


CALC = Tool(
    "calc_compound",
    "복리·적립식 투자 결과를 계산한다. 원리금을 직접 계산하지 말고 이 도구를 쓴다. 금액은 원, 이율은 연 %.",
    {
        "type": "object",
        "properties": {
            "principal": {"type": "number", "minimum": 0, "maximum": 1e12, "description": "처음 넣는 돈(원)"},
            "rate": {"type": "number", "minimum": -50, "maximum": 100, "description": "연 수익률(%). 5% 면 5"},
            "years": {"type": "number", "minimum": 0.5, "maximum": 60, "description": "기간(년)"},
            "monthly": {"type": "number", "minimum": 0, "maximum": 1e9, "description": "매월 더 넣는 돈(원)"},
        },
        "required": ["principal", "rate", "years"],
    },
    calc_compound,
    _FINANCE,
)
