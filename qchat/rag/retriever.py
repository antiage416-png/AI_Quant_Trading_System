"""질문 → 프롬프트에 넣을 청크. 고정 RAG 경로가 쓴다."""

from __future__ import annotations

from ..engine.context import Chunk
from .search import Hit, Searcher
from .store import PUBLIC


def to_chunk(h: Hit) -> Chunk:
    return Chunk(h.chunk_id, h.title, h.body, h.section_path, h.as_of, h.volatile, h.n_tokens)


class Retriever:
    def __init__(self, searcher: Searcher):
        self.searcher = searcher

    def __call__(self, question: str, history: list[dict], user_id: str = PUBLIC) -> list[Chunk]:
        hits = self.searcher.search(question, owner=user_id)
        if not hits:  # "그럼 낮으면 좋은 거야?" 같은 이어지는 질문은 앞 질문과 합쳐 다시 찾는다
            prev = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
            if prev:
                hits = self.searcher.search(f"{prev} {question}", owner=user_id)
        return [to_chunk(h) for h in hits]
