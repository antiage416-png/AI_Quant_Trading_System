"""테스트 전용 가짜 임베딩(결정적 해시 벡터). 운영 코드에서 쓰지 않는다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from qchat.rag.config import RagConfig
from qchat.rag.ingest import ingest_corpus
from qchat.rag.query import Synonyms, tokenize
from qchat.rag.search import Searcher
from qchat.rag.store import RagStore


class FakeEmbedder:
    dim = 256

    def __init__(self, name="fake", model="fake/hash"):
        self.name, self.model, self.calls = name, model, 0

    def _one(self, text):
        v = np.full(self.dim, 1e-6)
        for t in tokenize(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v / np.linalg.norm(v)

    def embed_passages(self, texts):
        self.calls += len(texts)
        return np.array([self._one(t) for t in texts])

    def embed_query(self, text):
        return self._one(text)


def count(text: str) -> int:
    return len(text.split())


DOCS = {
    "per.txt": "# 가치평가\n\n## 주가수익비율\n\n주가수익비율은 주가를 주당순이익으로 나눈 값이다. 이익의 몇 배에 거래되는지 보여 준다.\n",
    "tax.txt": "# 세금\n\n## 배당\n\n배당소득에는 15.4% 세율로 원천징수한다. 2024년 기준이다.\n\n## 서론\n\n세금 문서의 서론이다. 나라 살림에 쓰인다.\n",
    "etf.txt": "# 펀드\n\n## 상장지수펀드\n\n상장지수펀드는 거래소에서 실시간으로 사고파는 펀드다. 추적오차를 확인한다.\n",
}


def make_searcher(tmp_path: Path, docs: dict | None = None, embedder=None, min_score: float = 0.05) -> Searcher:
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    docs = docs or DOCS
    for name, text in docs.items():
        (corpus / name).write_text(text, encoding="utf-8")
    manifest = [
        {
            "file": n,
            "source": f"test/{n}",
            "title": t.split("\n")[0][2:],
            "as_of": "2024-12-31" if n == "tax.txt" else "unknown",
            "license": "unknown",
            "doc_version": "1",
            "volatile": n == "tax.txt",
        }
        for n, t in docs.items()
    ]
    (corpus / "manifest.json").write_text(json.dumps({"documents": manifest}), encoding="utf-8")
    raw = {
        "domain": "finance",
        "corpus_dir": str(corpus),
        "embedder": "fake",
        "embedders": {"fake": {"model": "fake/hash", "dim": 256, "min_score": min_score}},
        "chunk": {"min_tokens": 5, "max_tokens": 60, "overlap_tokens": 5},
        "search": {"k": 6, "k_vec": 20, "k_bm25": 20, "rrf_k": 60, "duplicate_jaccard": 0.85},
        "upload": {"max_mb": 1, "max_pages": 3, "max_chars": 20000, "max_documents": 3},
    }
    cfg = RagConfig(raw, tmp_path / "data")
    store = RagStore(cfg.data_dir, embedder or FakeEmbedder())
    ingest_corpus(store, cfg, count)
    return Searcher(store, Synonyms([["PER", "주가수익비율"], ["ETF", "상장지수펀드"]]), cfg)
