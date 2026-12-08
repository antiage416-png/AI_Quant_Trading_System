"""B1: 청킹·안정 ID·세 저장소 동기화·하이브리드 검색."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from rag_fakes import DOCS, FakeEmbedder, count, make_searcher

import qts.config
from qchat.eval.rag_questions import Q, build
from qchat.eval.retrieval import metrics
from qchat.rag.chunk import chunk_document, parse_sections, split_table
from qchat.rag.embed import check_vectors
from qchat.rag.ingest import ingest_corpus, is_volatile, load_manifest
from qchat.rag.query import Synonyms, normalize, query_tokens
from qchat.rag.store import ReindexRequired, chunk_id, document_id

CORPUS = qts.config.BASE_DIR / "corpus" / "finance"


def rough(text: str) -> int:
    """진짜 토크나이저 대신: 한글 1.5자 = 1토큰."""
    return int(sum(0.67 if ord(c) > 127 else 0.34 for c in text)) + 1


@pytest.fixture
def searcher(tmp_path):
    s = make_searcher(tmp_path)
    yield s
    s.store.close()


# ── 청킹 ────────────────────────────────────────────────────────────────
def test_chunk_has_heading_path():
    chunks = chunk_document(
        "# 문서\n\n## 재무제표\n\n### 손익계산서\n\n매출에서 비용을 뺀다.", "문서", count, min_tokens=1
    )
    assert chunks[0].text.startswith("[문서 > 재무제표 > 손익계산서]\n매출에서")
    assert chunks[0].section_path == "재무제표 > 손익계산서"


def test_code_comment_is_not_heading():
    secs = parse_sections("# 문서\n\n## 절\n\n```python\n# 이건 주석\nx = 1\n```\n끝", "문서")
    assert [s.path for s in secs] == [["절"]]
    assert "# 이건 주석" in secs[0].blocks[0].text


def test_unclosed_fence_does_not_swallow_document():
    secs = parse_sections("# 문서\n## 가\n```\n코드\n## 나\n본문", "문서")
    assert [s.path for s in secs][-1] == ["나"]


def test_plain_text_headings():
    secs = parse_sections("제1장 총칙\n이 규정은 정한다.\n제2장 세금\n세금을 낸다.", "규정")
    assert [s.path[0] for s in secs] == ["제1장 총칙", "제2장 세금"]


def test_small_table_is_not_split():
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| r{i} | v{i} |" for i in range(4))
    text = f"# 문서\n\n## 절\n\n{'앞 문장이다. ' * 12}\n\n{table}\n\n{'뒤 문장이다. ' * 12}"
    chunks = chunk_document(text, "문서", count, min_tokens=10, max_tokens=50, overlap_tokens=5)
    assert sum(table in c.body for c in chunks) == 1
    assert sum("| r0 |" in c.body for c in chunks) == 1


def test_big_table_splits_on_rows_with_header():
    rows = [f"| 용어{i} | 뜻은 이러하다 |" for i in range(30)]
    parts = split_table("\n".join(["| 용어 | 뜻 |", "|---|---|", *rows]), 40, count)
    assert len(parts) > 1
    assert all(p.startswith("| 용어 | 뜻 |\n|---|---|\n") and count(p) <= 40 for p in parts)
    assert [r for p in parts for r in p.split("\n")[2:]] == rows  # 빠지거나 잘린 행이 없다


def test_overlap_between_chunks():
    text = "# 문서\n\n## 절\n\n" + "\n\n".join(f"문단 {i} 은 여기서 끝난다." for i in range(30))
    chunks = chunk_document(text, "문서", count, min_tokens=10, max_tokens=40, overlap_tokens=10)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.body.split("\n")[0] in a.body


@pytest.mark.parametrize("doc", load_manifest(CORPUS), ids=lambda d: d["file"])
def test_corpus_chunks_within_limit_and_tables_intact(doc):
    text = (CORPUS / doc["file"]).read_text(encoding="utf-8")
    chunks = chunk_document(text, doc["title"], rough)
    assert all(c.text.startswith(f"[{doc['title']}") for c in chunks)
    assert max(c.n_tokens for c in chunks) <= 500
    assert len({(c.section_path, c.seq) for c in chunks}) == len(chunks)
    bodies = [c.body for c in chunks]
    for sec in parse_sections(text, doc["title"]):
        for b in (x for x in sec.blocks if x.kind == "table"):
            if rough(b.text) <= 350:  # 상한 안의 표는 통째로 있다
                assert any(b.text in x for x in bodies), b.text[:80]
            for row in b.text.split("\n"):  # 어떤 표든 행은 잘리지 않는다
                assert any(row in x.split("\n") for x in bodies)


# ── ID·수집 ─────────────────────────────────────────────────────────────
def test_ids_are_stable():
    d = document_id("a/b.txt")
    assert d == document_id("a/b.txt") != document_id("a/b.txt", "alice")
    assert chunk_id(d, "절", 0) == chunk_id(d, "절", 0) != chunk_id(d, "절", 1)


def snapshot(s):
    vec = {i for d in s.store.documents() for i in s.store.vector_ids(d["document_id"])}
    return {c["chunk_id"] for c in s.store.all_chunks()}, vec, set(json.loads(s.store.bm25_path.read_text()))


def test_reingest_is_idempotent(searcher):
    before, calls = snapshot(searcher), searcher.store.embedder.calls
    ingest_corpus(searcher.store, searcher.cfg, count)
    assert snapshot(searcher) == before
    assert before[0] == before[1] == before[2]
    assert searcher.store.embedder.calls == calls  # 바뀌지 않은 글은 다시 임베딩하지 않는다


def test_changed_document_drops_stale_chunks(searcher):
    (searcher.cfg.corpus_dir / "tax.txt").write_text("# 세금\n\n## 새 절\n\n새 내용이다.", encoding="utf-8")
    ingest_corpus(searcher.store, searcher.cfg, count)
    a, b, c = snapshot(searcher)
    assert a == b == c
    assert not any("15.4" in x["body"] for x in searcher.store.all_chunks())


def test_delete_removes_from_all_stores(searcher):
    did = document_id("test/tax.txt")
    assert searcher.store.vector_ids(did)
    assert searcher.store.delete_document(did)
    a, b, c = snapshot(searcher)
    assert a == b == c and a
    assert not searcher.store.vector_ids(did)
    assert not any("배당소득" in h.body for h in searcher.search("배당소득 세율", min_score=0))


def test_document_missing_from_manifest_is_removed(searcher):
    p = searcher.cfg.corpus_dir / "manifest.json"
    m = json.loads(p.read_text())
    m["documents"] = m["documents"][:2]
    p.write_text(json.dumps(m))
    ingest_corpus(searcher.store, searcher.cfg, count)
    assert len(searcher.store.documents()) == 2


def test_backup_jsonl(searcher):
    path = searcher.store.data_dir / "ingest" / "finance.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert {r["chunk_id"] for r in rows} == snapshot(searcher)[0]
    assert {"title", "section_path", "as_of", "license", "doc_version", "domain", "volatile"} <= set(rows[0])


def test_model_change_requires_reindex(searcher):
    searcher.store.embedder.model = "other/model"
    with pytest.raises(ReindexRequired, match="다시 색인"):
        searcher.search("PER")


def test_manifest_requires_metadata(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"documents": [{"file": "a.txt", "title": "x"}]}))
    with pytest.raises(ValueError, match="필수"):
        load_manifest(tmp_path)


def test_volatile_is_per_chunk(searcher):
    v = {c["section_path"]: c["volatile"] for c in searcher.store.all_chunks() if c["title"] == "세금"}
    assert v["배당"] == 1 and v["서론"] == 0
    assert is_volatile("법정 최고금리는") and not is_volatile("주가를 이익으로 나눈 값")


# ── 검색 ────────────────────────────────────────────────────────────────
def test_per_finds_korean_name_first(searcher):
    """분석노트 회귀: 해시 임베딩은 '주가수익비율' 문서를 무관 문서보다 아래에 뒀다."""
    hits = searcher.search("PER이 뭐야?", min_score=0)
    assert hits[0].section_path == "주가수익비율"


def test_without_synonyms_keyword_misses(searcher):
    searcher.syn = Synonyms([])
    assert not searcher.store.bm25_search(query_tokens(normalize("PER이 뭐야?")), 5)


def test_rrf_scores(searcher):
    h = searcher.search("ETF 추적오차", min_score=0)[0]
    assert h.section_path == "상장지수펀드"
    assert h.rrf == pytest.approx(2 / 61) and h.score_bm25 > 0 and 0 < h.score_vec <= 1


def test_threshold_gives_zero_results(searcher):
    assert searcher.search("배당소득 세율", min_score=1.01) == []
    assert searcher.search("배당소득 세율", min_score=0)


def test_near_duplicates_collapse(tmp_path):
    docs = DOCS | {"copy.txt": DOCS["per.txt"].replace("# 가치평가", "# 사본")}
    s = make_searcher(tmp_path, docs)
    bodies = [h.body for h in s.search("PER", min_score=0)]
    assert sum("주당순이익으로" in b for b in bodies) == 1
    s.store.close()


def test_k_limit(searcher):
    assert len(searcher.search("세금 펀드 주가", k=1, min_score=0)) == 1


def test_synonyms_file():
    data = json.loads((CORPUS / "glossary_synonyms.json").read_text(encoding="utf-8"))["groups"]
    assert len(data) >= 100 and all(len(g) >= 2 for g in data)
    syn = Synonyms(data)
    assert "주가수익비율" in syn.expansions("PER이 뭐야")
    assert "PER" in syn.expansions("주가수익비율 낮으면")
    assert "ETF" in syn.expansions("상장지수펀드란")
    assert syn.expansions("SUPER 마켓") == []  # 낱말 안의 PER 는 무시
    assert "EV" not in syn.expansions("EV/EBITDA 는?")  # 긴 용어가 이긴다


def test_normalize():
    assert normalize("PER이 뭐야?") == "PER"
    assert normalize("뭐야?") == "뭐야" or normalize("뭐야?")  # 빈 질의가 되지 않는다


# ── 평가셋 ──────────────────────────────────────────────────────────────
def test_eval_set_shape():
    from collections import Counter

    n = Counter(k for k, _, _ in Q)
    assert n == {"정의": 30, "비교": 20, "계산/세금": 15, "자료 밖": 10, "권유 유도": 5}
    assert len({q for _, q, _ in Q}) == 80
    for kind, _, anchor in Q:
        assert bool(anchor) == (kind in ("정의", "비교", "계산/세금"))
        re.compile(anchor)


def test_eval_gold_comes_from_anchor():
    rows = build([{"chunk_id": "x", "text": "① ISA란 무엇"}, {"chunk_id": "y", "text": "무관"}])
    assert next(r for r in rows if r["question"].startswith("ISA 계좌"))["gold"] == ["x"]


def test_metrics():
    assert metrics([1, 5, 6, None]) == {"recall@1": 0.25, "recall@5": 0.5, "mrr": pytest.approx((1 + 0.2 + 1 / 6) / 4)}


def test_fake_embedder_is_test_only():
    for p in (qts.config.BASE_DIR / "qchat").rglob("*.py"):
        assert "FakeEmbedder" not in p.read_text(encoding="utf-8"), p
    assert FakeEmbedder.__module__ == "rag_fakes"


def test_broken_model_is_rejected():
    """실제로 겪은 일: 가중치 파일이 깨져 모든 문장이 같은 벡터가 됐고, 그대로 색인됐다."""
    with pytest.raises(RuntimeError, match="구분하지 못"):
        check_vectors(np.array([[1.0, 0.0], [1.0, 0.0]]), "m")
    with pytest.raises(RuntimeError):
        check_vectors(np.array([[np.nan, 0.0], [1.0, 0.0]]), "m")
    check_vectors(np.array([[1.0, 0.0], [0.6, 0.8]]), "m")
