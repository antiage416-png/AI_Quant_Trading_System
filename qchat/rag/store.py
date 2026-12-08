# 출처: domain-rag-lab app/services/{vector_store,hybrid_search}.py, app/ops/ingest_data_root.py @ 85b2959
#       (uuid5 point id, RRF 구조, 배치 upsert·JSONL 백업). 해시 임베딩·ILIKE·PostgreSQL 은 가져오지 않았다.
"""세 저장소를 함께 다룬다: Qdrant 로컬(벡터) · SQLite(원문) · BM25 파일(형태소 토큰)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from rank_bm25 import BM25Okapi

from .embed import Embedder
from .query import tokenize

NS = uuid.uuid5(uuid.NAMESPACE_URL, "qts/qchat/rag")
PUBLIC = ""  # owner 가 비어 있으면 모두가 보는 공용 문서

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY, owner TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL, as_of TEXT NOT NULL,
    license TEXT NOT NULL, doc_version TEXT NOT NULL, domain TEXT NOT NULL, volatile INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    owner TEXT NOT NULL, ord INTEGER NOT NULL, title TEXT NOT NULL, section_path TEXT NOT NULL, body TEXT NOT NULL,
    text TEXT NOT NULL, text_hash TEXT NOT NULL, n_tokens INTEGER NOT NULL, has_table INTEGER NOT NULL,
    as_of TEXT NOT NULL, license TEXT NOT NULL, doc_version TEXT NOT NULL, domain TEXT NOT NULL, volatile INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks (document_id, ord);
"""


class RagError(RuntimeError):
    """검색을 쓸 수 없다. 글은 사용자에게 그대로 보여 준다."""


class ReindexRequired(RagError):
    """색인과 임베딩 모델이 다르거나 색인이 비어 있다."""


def document_id(source: str, owner: str = PUBLIC) -> str:
    return str(uuid.uuid5(NS, f"{owner}\x1f{source}" if owner else source))


def chunk_id(doc_id: str, section_path: str, seq: int) -> str:
    return str(uuid.uuid5(NS, f"{doc_id}\x1f{section_path}\x1f{seq}"))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class RagStore:
    """Qdrant 로컬 모드는 한 프로세스만 폴더를 열 수 있다. 벡터가 필요할 때 연다."""

    def __init__(self, data_dir: Path, embedder: Embedder, domain: str = "finance"):
        self.data_dir, self.embedder, self.domain = Path(data_dir), embedder, domain
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.data_dir / "rag.db", timeout=5.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.collection = f"{domain}_{embedder.name}"
        self.bm25_path = self.data_dir / "bm25" / f"{domain}.json"
        self._qdrant: QdrantClient | None = None
        self._bm25: tuple[int, list[str], list[str], BM25Okapi] | None = None  # (mtime, ids, owners, index)

    def close(self) -> None:
        if self._qdrant is not None:
            self._qdrant.close()
        self.conn.close()

    # ── 벡터 ────────────────────────────────────────────────────────────
    @property
    def qdrant(self) -> QdrantClient:
        if self._qdrant is None:
            try:
                self._qdrant = QdrantClient(path=str(self.data_dir / "qdrant"), force_disable_check_same_thread=True)
            except RuntimeError as e:
                raise RagError(
                    "data/qdrant 를 다른 프로세스가 쓰고 있습니다. 실행 중인 qchat(화면 등)을 닫고 다시 시도하세요."
                ) from e
        return self._qdrant

    def _meta(self) -> dict:
        return {"model": self.embedder.model, "dim": self.embedder.dim}

    def check_collection(self) -> None:
        if not self.qdrant.collection_exists(self.collection):
            raise ReindexRequired(f"색인이 없습니다. `qchat ingest --embedder {self.embedder.name}` 를 실행하세요.")
        meta = self.qdrant.get_collection(self.collection).config.metadata or {}
        if meta != self._meta():
            raise ReindexRequired(
                f"색인 모델 {meta} 과 설정 {self._meta()} 이 다릅니다. "
                f"`qchat ingest --embedder {self.embedder.name} --rebuild` 로 다시 색인하세요."
            )

    def ensure_collection(self, rebuild: bool = False) -> None:
        if rebuild and self.qdrant.collection_exists(self.collection):
            self.qdrant.delete_collection(self.collection)
        if not self.qdrant.collection_exists(self.collection):
            self.qdrant.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE),
                metadata=self._meta(),
            )
        self.check_collection()

    def _point_hashes(self, ids: list[str]) -> dict[str, str]:
        got = self.qdrant.retrieve(self.collection, ids, with_payload=["text_hash"])
        return {str(p.id): p.payload["text_hash"] for p in got}

    def vector_ids(self, doc_id: str) -> set[str]:
        flt = qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=doc_id))])
        points, _ = self.qdrant.scroll(self.collection, scroll_filter=flt, limit=100_000, with_payload=False)
        return {str(p.id) for p in points}

    # ── 쓰기 ────────────────────────────────────────────────────────────
    def _embed(self, todo: list[dict], batch: int = 32, progress=None) -> None:
        for i in range(0, len(todo), batch):
            part = todo[i : i + batch]
            vecs = self.embedder.embed_passages([r["text"] for r in part])
            self.qdrant.upsert(
                self.collection,
                [
                    qm.PointStruct(
                        id=r["chunk_id"],
                        vector=np.asarray(v, dtype=float).tolist(),
                        payload={k: r[k] for k in ("document_id", "owner", "text_hash")},
                    )
                    for r, v in zip(part, vecs, strict=True)
                ],
            )
            if progress:
                progress(min(i + batch, len(todo)), len(todo))

    def embed_private(self) -> int:
        """벡터가 없는 사용자 문서 청크를 다시 임베딩한다(색인을 새로 만들었거나 임베딩 모델을 바꾼 뒤)."""
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM chunks WHERE owner <> ?", (PUBLIC,))]
        have = self._point_hashes([r["chunk_id"] for r in rows]) if rows else {}
        todo = [r for r in rows if have.get(r["chunk_id"]) != r["text_hash"]]
        self._embed(todo)
        return len(todo)

    def upsert_document(self, doc: dict, chunks: list, *, owner: str = PUBLIC, progress=None, batch: int = 32) -> dict:
        """문서 하나를 덮어쓴다. 없어진 청크는 지우고, 글이 그대로인 청크는 다시 임베딩하지 않는다.

        순서: 새 벡터 → SQLite(한 트랜잭션) → 옛 벡터 삭제 → BM25. 중간에 끊겨도 다시 수집하면 맞춰진다.
        """
        self.ensure_collection()
        did = document_id(doc["source"], owner)
        rows = []
        for n, c in enumerate(chunks):
            rows.append(
                {
                    "chunk_id": chunk_id(did, c.section_path, c.seq),
                    "document_id": did,
                    "owner": owner,
                    "ord": n,
                    "title": doc["title"],
                    "section_path": c.section_path,
                    "body": c.body,
                    "text": c.text,
                    "text_hash": text_hash(c.text),
                    "n_tokens": c.n_tokens,
                    "has_table": int(c.has_table),
                    "as_of": doc["as_of"],
                    "license": doc["license"],
                    "doc_version": doc["doc_version"],
                    "domain": self.domain,
                    "volatile": int(doc.get("chunk_volatile", lambda _: doc["volatile"])(c.body)),
                }
            )
        ids = {r["chunk_id"] for r in rows}
        have = self._point_hashes(list(ids)) if ids else {}
        todo = [r for r in rows if have.get(r["chunk_id"]) != r["text_hash"]]
        todo.sort(key=lambda r: r["n_tokens"])  # 길이가 비슷한 것끼리 묶어야 빠르다
        self._embed(todo, batch, progress)
        fields = ("source", "title", "as_of", "license", "doc_version")
        with self.conn:
            self.conn.execute("DELETE FROM documents WHERE document_id = ?", (did,))  # 청크도 함께 지워진다
            self.conn.execute(
                "INSERT INTO documents (document_id, owner, source, title, as_of, license, doc_version, domain, volatile,"
                " ingested_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    did,
                    owner,
                    *(doc[f] for f in fields),
                    self.domain,
                    int(doc["volatile"]),
                    datetime.now(UTC).isoformat(),
                ),
            )
            if rows:
                cols = ", ".join(rows[0])
                marks = ", ".join(f":{k}" for k in rows[0])
                self.conn.executemany(f"INSERT INTO chunks ({cols}) VALUES ({marks})", rows)
        stale = self.vector_ids(did) - ids
        if stale:
            self.qdrant.delete(self.collection, qm.PointIdsList(points=list(stale)))
        return {"document_id": did, "chunks": len(rows), "embedded": len(todo), "removed": len(stale)}

    def delete_document(self, did: str, *, owner: str = PUBLIC) -> bool:
        """세 저장소(모든 임베딩 컬렉션 포함)에서 지운다. 남의 문서는 지우지 못한다."""
        r = self.conn.execute("SELECT owner FROM documents WHERE document_id = ?", (did,)).fetchone()
        if r is None or r["owner"] != owner:
            return False
        flt = qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=did))])
        for c in self.qdrant.get_collections().collections:
            self.qdrant.delete(c.name, qm.FilterSelector(filter=flt))
        with self.conn:
            self.conn.execute("DELETE FROM documents WHERE document_id = ?", (did,))
        self.rebuild_bm25()
        return True

    def rebuild_bm25(self) -> None:
        old: dict = {}
        if self.bm25_path.exists():
            old = json.loads(self.bm25_path.read_text(encoding="utf-8"))
        new = {}
        for r in self.conn.execute("SELECT chunk_id, owner, text, text_hash FROM chunks ORDER BY document_id, ord"):
            o = old.get(r["chunk_id"])
            keep = o and o["hash"] == r["text_hash"]
            toks = o["tokens"] if keep else tokenize(r["text"])
            new[r["chunk_id"]] = {"owner": r["owner"], "hash": r["text_hash"], "tokens": toks}
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.bm25_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(new, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.bm25_path)
        self._bm25 = None

    # ── 읽기 ────────────────────────────────────────────────────────────
    def documents(self, owner: str = PUBLIC) -> list[dict]:
        sql = (
            "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.document_id) AS n_chunks"
            " FROM documents d WHERE owner = ? ORDER BY title"
        )
        return [dict(r) for r in self.conn.execute(sql, (owner,))]

    def get_chunks(self, ids: list[str], owner: str = PUBLIC) -> dict[str, dict]:
        """공용 문서와 owner 본인 문서만 돌려준다."""
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        sql = f"SELECT * FROM chunks WHERE chunk_id IN ({marks}) AND owner IN (?, ?)"
        return {r["chunk_id"]: dict(r) for r in self.conn.execute(sql, (*ids, PUBLIC, owner))}

    def all_chunks(self, owner: str = PUBLIC) -> list[dict]:
        sql = "SELECT * FROM chunks WHERE owner IN (?, ?) ORDER BY document_id, ord"
        return [dict(r) for r in self.conn.execute(sql, (PUBLIC, owner))]

    def vector_search(self, query: str, limit: int, owner: str = PUBLIC) -> tuple[np.ndarray, list[tuple[str, float]]]:
        self.check_collection()
        v = np.asarray(self.embedder.embed_query(query), dtype=float)
        flt = qm.Filter(must=[qm.FieldCondition(key="owner", match=qm.MatchAny(any=sorted({PUBLIC, owner})))])
        res = self.qdrant.query_points(self.collection, query=v.tolist(), query_filter=flt, limit=limit)
        return v, [(str(p.id), float(p.score)) for p in res.points]

    def vector_scores(self, v: np.ndarray, ids: list[str]) -> dict[str, float]:
        if not ids:
            return {}
        n = np.linalg.norm(v) or 1.0
        got = self.qdrant.retrieve(self.collection, ids, with_vectors=True, with_payload=False)
        return {str(p.id): float(np.dot(v, p.vector) / (n * (np.linalg.norm(p.vector) or 1.0))) for p in got}

    def bm25_search(self, tokens: list[str], limit: int, owner: str = PUBLIC) -> list[tuple[str, float]]:
        if not self.bm25_path.exists():
            raise ReindexRequired("키워드 색인이 없습니다. `qchat ingest` 를 실행하세요.")
        mtime = self.bm25_path.stat().st_mtime_ns
        if self._bm25 is None or self._bm25[0] != mtime:
            data = json.loads(self.bm25_path.read_text(encoding="utf-8"))
            toks = [d["tokens"] or ["\x00"] for d in data.values()]
            index = BM25Okapi(toks) if toks else None
            self._bm25 = (mtime, list(data), [d["owner"] for d in data.values()], index)
        _, ids, owners, index = self._bm25
        if index is None or not tokens:
            return []
        scores = index.get_scores(tokens)
        order = np.argsort(-scores, kind="stable")
        hits = [(ids[i], float(scores[i])) for i in order if scores[i] > 0 and owners[i] in (PUBLIC, owner)]
        return hits[:limit]
