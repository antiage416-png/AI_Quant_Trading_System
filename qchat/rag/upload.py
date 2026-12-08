"""사용자 문서 올리기 (B5-C). 공용 문서와 같은 수집 과정을 쓰고 owner 로 나눈다 — 올린 사람만 검색하고 지울 수 있다.

lumina app/routes/documents.py @ 3459717 은 업로드를 공용 컬렉션에 넣고 검색 때 사용자를 거르지 않아 남의 문서가 섞였다.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import PurePath

from .embed import token_counter
from .ingest import ingest_text
from .store import RagStore

EXTENSIONS = (".md", ".txt", ".pdf")


class UploadError(ValueError):
    """올릴 수 없는 문서. 글은 사용자에게 그대로 보여 준다."""


def _pdf_text(content: bytes, max_pages: int) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise UploadError("암호가 걸린 PDF 는 읽을 수 없습니다")
        if len(reader.pages) > max_pages:
            raise UploadError(f"PDF 는 {max_pages}쪽까지 올릴 수 있습니다({len(reader.pages)}쪽)")
        return "\n\n".join(f"## {i}쪽\n\n{p.extract_text() or ''}" for i, p in enumerate(reader.pages, 1))
    except UploadError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        raise UploadError("PDF 를 읽지 못했습니다") from e


def extract_text(name: str, content: bytes, *, max_pages: int = 200) -> str:
    ext = PurePath(name).suffix.lower()
    if ext not in EXTENSIONS:
        raise UploadError(f"md·txt·pdf 만 올릴 수 있습니다({ext or '확장자 없음'})")
    if ext == ".pdf":
        text = _pdf_text(content, max_pages)
        body = "".join(x for x in text.splitlines() if not x.startswith("## "))
    else:
        for enc in ("utf-8-sig", "cp949"):
            try:
                text = body = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UploadError("글자 인코딩을 알 수 없습니다(UTF-8 로 저장해 주세요)")
    if not body.strip():
        raise UploadError("글을 찾지 못했습니다" + (" (스캔한 그림 PDF 는 읽지 못합니다)" if ext == ".pdf" else ""))
    return text.replace("\x00", "")


def add_document(store: RagStore, cfg, user_id: str, name: str, content: bytes, *, count=None, progress=None) -> dict:
    """같은 이름으로 다시 올리면 덮어쓴다."""
    if not user_id:
        raise UploadError("사용자를 알 수 없습니다")  # 빈 owner 는 공용 문서가 된다
    limits = cfg.raw["upload"]
    if len(content) > limits["max_mb"] * 1024 * 1024:
        raise UploadError(f"파일은 {limits['max_mb']}MB 까지 올릴 수 있습니다")
    name = PurePath(name.replace("\\", "/")).name
    others = [d for d in store.documents(user_id) if d["source"] != f"upload:{name}"]
    if len(others) >= limits["max_documents"]:
        raise UploadError(f"문서는 {limits['max_documents']}개까지 올릴 수 있습니다")
    text = extract_text(name, content, max_pages=limits["max_pages"])
    if len(text) > limits["max_chars"]:
        raise UploadError(f"글이 너무 깁니다({len(text):,}자, 최대 {limits['max_chars']:,}자)")
    doc = {
        "source": f"upload:{name}",
        "title": PurePath(name).stem,
        "as_of": "unknown",
        "license": "user",
        "doc_version": datetime.now(UTC).isoformat(timespec="seconds"),
        "volatile": False,
    }
    count = count or token_counter(cfg.raw["tokenizer"])
    r = ingest_text(store, text, doc, cfg, count, owner=user_id, progress=progress)
    store.rebuild_bm25()
    return r
