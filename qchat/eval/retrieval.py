"""검색 평가: qchat eval retrieval --embedder bge-m3|e5."""

from __future__ import annotations

import time

from ..rag.search import Searcher, open_searcher
from .rag_questions import load

ANSWERABLE = ("정의", "비교", "계산/세금")
MODES = ("vector", "bm25", "rrf")


def first_rank(hits: list, gold: set[str]) -> int | None:
    return next((i for i, h in enumerate(hits, 1) if h.chunk_id in gold), None)


def metrics(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {
        "recall@1": sum(r == 1 for r in ranks) / n,
        "recall@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def evaluate(s: Searcher, rows: list[dict], mode: str, min_score: float | None) -> dict:
    """recall@k = 정답 청크가 하나라도 k위 안에 있는 질문의 비율."""
    ranks, empty, misses, times = [], 0, [], []
    outside = [r for r in rows if r["type"] == "자료 밖"]
    for r in rows:
        t = time.monotonic()
        hits = s.search(r["question"], mode=mode, min_score=min_score)
        times.append(time.monotonic() - t)
        if r["type"] in ANSWERABLE:
            ranks.append(first_rank(hits, set(r["gold"])))
            if ranks[-1] is None or ranks[-1] > 5:
                misses.append((r["id"], r["question"], [f"{h.title} > {h.section_path}" for h in hits[:3]]))
        elif r["type"] == "자료 밖":
            empty += not hits
    out = metrics(ranks) | {"outside_empty": empty / (len(outside) or 1), "misses": misses}
    return out | {"median_ms": sorted(times)[len(times) // 2] * 1000}


def sweep(s: Searcher, rows: list[dict], thresholds: list[float]) -> list[dict]:
    return [{"min_score": t} | evaluate(s, rows, "rrf", t) for t in thresholds]


def main(args) -> int:
    rows = load()
    s = open_searcher(embedder=args.embedder)
    try:
        name = s.store.embedder.name
        s.search("준비")  # 모델을 미리 올려 지연 측정에서 뺀다
        t = s.cfg.min_score(name)
        print(f"임베딩 {name} · 질문 {len(rows)}개 · 임계값 {t}")
        print("| 방식 | Recall@1 | Recall@5 | MRR | 자료 밖 0개 | 중앙 지연 |\n|---|---|---|---|---|---|")
        for mode in MODES:
            m = evaluate(s, rows, mode, t)
            print(
                f"| {mode} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['mrr']:.3f} | {m['outside_empty']:.2f} | {m['median_ms']:.0f}ms |"
            )
        if args.misses:
            for i, q, top in m["misses"]:
                print(f"못 찾음 {i} {q}\n    " + "\n    ".join(top))
    finally:
        s.store.close()
    return 0
