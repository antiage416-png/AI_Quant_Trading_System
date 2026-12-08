"""search_bank_products(금융감독원 API 를 그때그때 부름, 저장 안 함), search_funds(수집해 둔 CSV)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ...engine.context import ServerContext
from ...engine.tools import Tool
from ...products.collect import CollectError, fetch_products, load_products_config
from ...products.store import KINDS, MAX_LIMIT, ProductStore

FSS = "금융상품통합비교공시시스템(금융감독원) 금융회사 상품정보"  # 이용약관 제9조 4항의 출처 표시
_FINANCE = frozenset({"finance"})
_KST = ZoneInfo("Asia/Seoul")
_WORD = {"type": "string", "minLength": 1, "maxLength": 30}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "description": "보여 줄 개수(기본 5)"}
_SPECIAL_CHARS = 80


def _day(at: str) -> str:
    return datetime.fromisoformat(at).astimezone(_KST).strftime("%Y-%m-%d") if len(at) > 10 else at


def _none(tool: str, what: str) -> dict:
    return {"data": [], "summary": f"{what} 자료가 아직 수집되지 않았습니다.", "source": {"tool": tool}, "asof": ""}


def product_tools(db_path: Path, get_fetch=None) -> list[Tool]:
    """get_fetch(): 금융감독원 API 를 부르는 함수를 준다. 없으면 예·적금은 조회하지 않는다(평가·테스트)."""

    def search_bank_products(ctx: ServerContext, kind: str, bank: str | None = None, **q) -> dict:
        source = {"tool": "search_bank_products", "origin": FSS}
        try:
            if get_fetch is None:
                raise CollectError("조회 기능이 꺼져 있습니다")
            s = fetch_products(get_fetch(), load_products_config()["groups"], [kind])
        except CollectError as e:
            summary = f"지금 {KINDS[kind]} 금리를 조회하지 못했습니다: {e}"
            return {"data": [], "summary": summary, "source": source, "asof": ""}
        try:
            total, rows = s.search_products(kind, company=bank, **q)
        finally:
            s.close()
        asof = min((_day(r["collected_at"]) for r in rows), default="")
        data = [
            {
                "company": r["company"],
                "name": r["name"],
                "months": r["months"],
                "base_rate_pct": r["rate"],
                "max_rate_pct": r["rate_max"],
                "interest": " ".join(x for x in (r["rate_type"], r["save_type"]) if x),
                "special_condition": r["special"][:_SPECIAL_CHARS],
                "member": r["member"],
                "max_limit": r["max_limit"],
            }
            for r in rows
        ]
        summary = f"조건에 맞는 {KINDS[kind]} 금리 {total}건 중 {len(data)}건 ({asof} 조회, 세전 연 이율)."
        if not data:
            summary = f"조건에 맞는 {KINDS[kind]} 상품이 없습니다."
        return {"data": data, "summary": summary, "source": source, "asof": asof}

    def search_funds(ctx: ServerContext, **q) -> dict:
        if not db_path.exists():
            return _none("search_funds", "펀드")
        s = ProductStore(db_path, readonly=True)
        try:
            total, rows = s.search_funds(**q)
            empty = not s.conn.execute("SELECT 1 FROM funds LIMIT 1").fetchone()
        finally:
            s.close()
        if empty:
            return _none("search_funds", "펀드")
        keys = ("name", "company", "type", "risk_grade", "return_1y", "fee", "asof")
        data = [{k: r[k] for k in keys} for r in rows]
        asof = min((r["asof"] for r in rows), default="")
        summary = (
            f"조건에 맞는 펀드 {total}개 중 {len(data)}개 (기준일 {asof}). 과거 수익률은 미래 수익을 보장하지 않습니다."
        )
        if not data:
            summary = "조건에 맞는 펀드가 수집한 자료에 없습니다."
        return {
            "data": data,
            "summary": summary,
            "source": {"tool": "search_funds", "origin": "사용자 제공 자료"},
            "asof": asof,
        }

    bank = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(KINDS), "description": "deposit=정기예금, saving=적금"},
            "months": {"type": "integer", "enum": [1, 3, 6, 12, 24, 36], "description": "만기(개월)"},
            "min_rate": {"type": "number", "minimum": 0, "maximum": 30, "description": "기본금리 하한(연 %)"},
            "bank": _WORD | {"description": "금융회사 이름 일부"},
            "keyword": _WORD | {"description": "상품 이름이나 우대 조건에 든 낱말"},
            "sort": {"type": "string", "enum": ["base", "max"], "description": "base=기본금리순(기본), max=최고금리순"},
            "limit": _LIMIT,
        },
        "required": ["kind"],
    }
    funds = {
        "type": "object",
        "properties": {
            "type": _WORD | {"description": "펀드 유형. 예: 주식형, 채권형"},
            "max_risk_grade": {
                "type": "integer",
                "minimum": 1,
                "maximum": 6,
                "description": "허용할 가장 위험한 등급(1=매우 높은 위험, 6=매우 낮은 위험)",
            },
            "min_return_1y": {"type": "number", "minimum": -100, "maximum": 1000, "description": "1년 수익률 하한(%)"},
            "keyword": _WORD | {"description": "펀드·운용사 이름에 든 낱말"},
            "limit": _LIMIT,
        },
        "required": [],
    }
    return [
        Tool(
            "search_bank_products",
            "은행·저축은행의 정기예금·적금 금리를 조건으로 찾는다. 실제 상품의 금리를 물을 때 쓴다. 권하지 말고 조건에 맞는 자료만 보여 준다.",
            bank,
            search_bank_products,
            _FINANCE,
        ),
        Tool(
            "search_funds",
            "공모펀드의 1년 수익률·보수·위험등급을 조건으로 찾는다. 권하지 말고 조건에 맞는 자료만 보여 준다.",
            funds,
            search_funds,
            _FINANCE,
        ),
    ]
