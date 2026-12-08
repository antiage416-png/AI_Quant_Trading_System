"""하이브리드 검색: 벡터 20 + BM25 20 → RRF(k=60) → 임계값 → 0~k개 (PRD §5.2)."""

from __future__ import annotations

import functools
from dataclasses import dataclass

from .query import Synonyms, normalize, query_tokens, tokenize
from .store import PUBLIC, RagStore


@functools.lru_cache(maxsize=4096)
def _words(body: str) -> frozenset[str]:
    return frozenset(tokenize(body))


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    title: str
    section_path: str
    as_of: str
    volatile: bool
    body: str
    score_vec: float
    score_bm25: float | None
    rrf: float
    n_tokens: int = 0


class Searcher:
    def __init__(self, store: RagStore, synonyms: Synonyms, cfg):
        self.store, self.syn, self.cfg = store, synonyms, cfg

    def search(
        self,
        query: str,
        k: int | None = None,
        *,
        owner: str = PUBLIC,
        mode: str = "rrf",
        min_score: float | None = None,
    ) -> list[Hit]:
        """mode: rrf | vector | bm25. min_score: 코사인 유사도 임계값(기본은 설정값, 0 이면 거르지 않음)."""
        s = self.cfg.search
        k = k or s["k"]
        if min_score is None:
            min_score = self.cfg.min_score(self.store.embedder.name)
        norm = normalize(query)
        extra = self.syn.expansions(norm)
        vec_query = f"{norm} ({', '.join(extra)})" if extra else norm
        v, vec = self.store.vector_search(vec_query, s["k_vec"], owner)
        kw = self.store.bm25_search(query_tokens(norm) + query_tokens(" ".join(extra)), s["k_bm25"], owner)
        lists = {"rrf": [vec, kw], "vector": [vec], "bm25": [kw]}[mode]
        rrf: dict[str, float] = {}
        for hits in lists:
            for rank, (cid, _) in enumerate(hits, 1):
                rrf[cid] = rrf.get(cid, 0.0) + 1 / (s["rrf_k"] + rank)
        score_kw, score_vec = dict(kw), dict(vec)
        score_vec |= self.store.vector_scores(v, [c for c in rrf if c not in score_vec])
        rows = self.store.get_chunks(list(rrf), owner)
        out: list[Hit] = []
        seen: list[frozenset[str]] = []
        for cid in sorted(rrf, key=lambda c: (-rrf[c], -score_vec.get(c, 0.0), c)):
            r = rows.get(cid)
            if r is None or score_vec.get(cid, 0.0) < min_score:
                continue
            words = _words(r["body"])  # 코퍼스에 같은 글이 여러 문서에 실려 있다 → 거의 같은 청크는 하나만
            if any(len(words & w) >= s["duplicate_jaccard"] * max(len(words | w), 1) for w in seen):
                continue
            seen.append(words)
            out.append(
                Hit(
                    chunk_id=cid,
                    title=r["title"],
                    section_path=r["section_path"],
                    as_of=r["as_of"],
                    volatile=bool(r["volatile"]),
                    body=r["body"],
                    score_vec=score_vec[cid],
                    score_bm25=score_kw.get(cid),
                    rrf=rrf[cid],
                    n_tokens=r["n_tokens"],
                )
            )
            if len(out) == k:
                break
        return out


def open_searcher(cfg=None, embedder: str | None = None) -> Searcher:
    from .config import load_rag_config
    from .embed import get_embedder

    cfg = cfg or load_rag_config()
    store = RagStore(cfg.data_dir, get_embedder(cfg, embedder), cfg.raw["domain"])
    return Searcher(store, Synonyms.load(cfg.corpus_dir / "glossary_synonyms.json"), cfg)
