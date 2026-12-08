"""코퍼스 수집: manifest → 청킹 → 세 저장소 + data/ingest/*.jsonl 백업."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from .chunk import chunk_document
from .store import PUBLIC, RagStore, document_id

REQUIRED = ("file", "source", "title", "as_of", "license", "doc_version", "volatile")
# 바뀌는 정보(세율·한도·규정·상품 조건)가 실제로 든 청크만 volatile 로 본다. 문서 단위로만 보면 용어 정의에도 경고가 붙는다.
_VOLATILE = re.compile(
    r"세율|과세|비과세|공제|한도|원천징수|거래세|농특세|시행|개정|상장폐지|상폐|수수료|보수율|기준금리|법정\s*최고금리|예금자\s*보호"
    r"|상한|요건|20[12]\d년|20[12]\d-\d\d|현재가"
)


def is_volatile(body: str) -> bool:
    return bool(_VOLATILE.search(body))


def load_manifest(corpus_dir: Path) -> list[dict]:
    docs = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))["documents"]
    for d in docs:
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            raise ValueError(f"manifest 항목에 필수 값이 없습니다: {d.get('file')} {missing}")
        if Path(d["file"]).name != d["file"]:
            raise ValueError(f"manifest 파일 이름에 경로를 쓸 수 없습니다: {d['file']}")
    return docs


def ingest_text(store: RagStore, text: str, doc: dict, cfg, count, *, owner: str = PUBLIC, progress=None) -> dict:
    chunks = chunk_document(text, doc["title"], count, **cfg.chunk)
    doc = doc | {"chunk_volatile": (lambda body: is_volatile(body)) if doc["volatile"] else (lambda _: False)}
    return store.upsert_document(doc, chunks, owner=owner, progress=progress) | {"source": doc["source"]}


def ingest_corpus(
    store: RagStore, cfg, count, *, rebuild: bool = False, log: Callable[[str], None] = lambda s: None
) -> dict:
    """manifest 에 없는 공용 문서는 지운다(코퍼스와 색인을 같게 유지)."""
    docs = load_manifest(cfg.corpus_dir)
    store.ensure_collection(rebuild=rebuild)
    results = []
    for d in docs:
        text = (cfg.corpus_dir / d["file"]).read_text(encoding="utf-8")
        r = ingest_text(store, text, d, cfg, count, progress=lambda i, n, f=d["file"]: log(f"  {f}: 임베딩 {i}/{n}"))
        log(f"{d['file']}: 청크 {r['chunks']} · 새로 임베딩 {r['embedded']} · 삭제 {r['removed']}")
        results.append(r)
    keep = {document_id(d["source"]) for d in docs}
    for old in store.documents():
        if old["document_id"] not in keep:
            store.delete_document(old["document_id"])
            log(f"manifest 에 없어 삭제: {old['source']}")
    n = store.embed_private()  # --rebuild 나 임베딩 교체로 벡터가 사라진 사용자 문서
    if n:
        log(f"사용자 문서 청크 {n}개를 다시 임베딩")
    store.rebuild_bm25()
    path = write_backup(store)
    return {"documents": len(docs), "chunks": sum(r["chunks"] for r in results), "backup": path, "results": results}


def write_backup(store: RagStore) -> Path:
    path = store.data_dir / "ingest" / f"{store.domain}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in store.all_chunks():
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return path
