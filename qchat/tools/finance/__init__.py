"""금융 상담 도구 세트 (PRD §5.4)."""

from pathlib import Path

from ...engine.tools import ToolRegistry
from ..docs import search_docs_tool
from .products import product_tools
from .tools import CALC, glossary_tool


def build_registry(get_searcher, products_db: Path, get_fetch=None) -> ToolRegistry:
    r = ToolRegistry()
    docs = [search_docs_tool(get_searcher, {"finance"}), glossary_tool(get_searcher)]
    for tool in [*docs, CALC, *product_tools(products_db, get_fetch)]:
        r.register(tool)
    return r
