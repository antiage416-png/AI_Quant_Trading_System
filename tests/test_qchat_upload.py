"""B5-C: 사용자 문서 — 남에게 보이지 않고, 지우면 세 저장소에서 사라진다."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from rag_fakes import DOCS, FakeEmbedder, count, make_searcher

from qchat.app import finance_doc_agent, finance_service
from qchat.config import ChatConfig
from qchat.engine.context import ServerContext
from qchat.engine.tools import execute
from qchat.llm.base import ToolCall
from qchat.llm.fake import FakeLLMClient, text_turn
from qchat.rag.ingest import ingest_corpus
from qchat.rag.retriever import Retriever
from qchat.rag.search import Searcher
from qchat.rag.store import RagStore
from qchat.rag.upload import UploadError, add_document, extract_text
from qchat.store import ChatStore
from qchat.tools.finance import build_registry

SECRET = "# 내 메모\n\n## 비밀계획\n\n두루미 작전은 비상금으로 두루미 저축을 시작하는 계획이다.\n"
Q = "두루미 작전 계획"


@pytest.fixture
def s(tmp_path):
    s = make_searcher(tmp_path)
    yield s
    s.store.close()


def add(s, user="A", name="메모.md", text=SECRET):
    return add_document(s.store, s.cfg, user, name, text.encode(), count=count)


def found(s, user):
    return [h.title for h in s.search(Q, owner=user) if "두루미" in h.body]


# ── 격리 ────────────────────────────────────────────────────────────────
def test_other_user_never_sees_upload(s, tmp_path):
    add(s)
    assert found(s, "A") == ["메모"]
    for mode in ("vector", "bm25", "rrf"):
        for user in ("B", ""):
            hits = s.search(Q, owner=user, mode=mode, min_score=-1)
            assert not any("두루미" in h.body for h in hits), (mode, user)
    cid = s.search(Q, owner="A")[0].chunk_id
    assert s.store.get_chunks([cid], "B") == {} and s.store.documents("B") == []
    assert not any("두루미" in c.text for c in Retriever(s)(Q, [], "B"))
    backup = (s.store.data_dir / "ingest" / "finance.jsonl").read_text(encoding="utf-8")
    assert "두루미" not in backup


def test_tools_and_final_documents_are_isolated(s):
    add(s)
    reg = build_registry(lambda: s, Path("없음.db"))
    for user, seen in (("A", True), ("B", False)):
        ctx = ServerContext.for_bot(user, "s", "finance")
        for name, args in (("search_docs", {"query": Q}), ("glossary_lookup", {"term": "두루미"})):
            assert ("비상금" in json.dumps(execute(reg, ctx, ToolCall("1", name, args)), ensure_ascii=False)) == seen
    agent = finance_doc_agent(FakeLLMClient([]), ChatConfig(), s)
    cid = s.search(Q, owner="A")[0].chunk_id
    assert agent._get_chunks([cid], "B") == {} and cid in agent._get_chunks([cid], "A")


def test_chat_uses_upload_only_for_owner(s, tmp_path):
    add(s)
    for user, seen in (("A", True), ("B", False)):
        llm, store = FakeLLMClient([text_turn("자료에서 확인되지 않습니다.")]), ChatStore(tmp_path / "c.db")
        finance_service(llm, ChatConfig(), store, s).ask(user, "finance", Q)
        assert ("비상금" in json.dumps(llm.calls, ensure_ascii=False)) == seen
        store.close()


def test_same_name_of_two_users_do_not_mix(s):
    add(s, "A")
    add(s, "B", text=SECRET.replace("비상금", "월급"))
    assert "비상금" in s.search(Q, owner="A")[0].body and "월급" in s.search(Q, owner="B")[0].body


# ── 덮어쓰기·삭제·다시 색인 ─────────────────────────────────────────────
def places(s, did):
    sql = s.store.conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = ?", (did,)).fetchone()[0]
    ids = {c["chunk_id"] for c in s.store.all_chunks("A") if c["document_id"] == did}
    bm25 = json.loads(s.store.bm25_path.read_text(encoding="utf-8"))
    return sql, len(s.store.vector_ids(did)), sum(x["owner"] == "A" for x in bm25.values()), len(ids)


def test_delete_removes_from_three_stores(s):
    did = add(s)["document_id"]
    assert all(places(s, did))
    assert not s.store.delete_document(did, owner="B") and all(places(s, did))  # 남은 지우지 못한다
    assert s.store.delete_document(did, owner="A")
    assert places(s, did) == (0, 0, 0, 0) and found(s, "A") == []
    assert len(s.store.documents()) == len(DOCS)  # 공용 문서는 그대로


def test_upload_again_replaces(s):
    a = add(s)
    b = add(s, text=SECRET.replace("두루미 작전", "기러기 작전"))
    assert a["document_id"] == b["document_id"] and len(s.store.documents("A")) == 1


def test_public_ingest_keeps_uploads(s):
    add(s)
    ingest_corpus(s.store, s.cfg, count)
    assert found(s, "A") == ["메모"]
    ingest_corpus(s.store, s.cfg, count, rebuild=True)
    assert found(s, "A") == ["메모"]


def test_uploads_follow_embedder_change(s, tmp_path):
    add(s)
    s.store.close()
    other = RagStore(s.cfg.data_dir, FakeEmbedder("fake2"))
    ingest_corpus(other, s.cfg, count)
    s.cfg.raw["embedders"]["fake2"] = s.cfg.raw["embedders"]["fake"]
    assert found(Searcher(other, s.syn, s.cfg), "A") == ["메모"]
    other.close()


# ── 파일 검사 ───────────────────────────────────────────────────────────
def pdf(pages=1, password=None):
    w, out = PdfWriter(), io.BytesIO()
    for _ in range(pages):
        w.add_blank_page(200, 200)
    if password:
        w.encrypt(password, algorithm="RC4-128")
    w.write(out)
    return out.getvalue()


def text_pdf(text):
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (i, o)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref


@pytest.mark.parametrize(
    ("name", "content", "why"),
    [
        ("a.exe", b"x", "md·txt·pdf"),
        ("a", b"x", "확장자"),
        ("a.txt", b"  \n", "글을 찾지"),
        ("a.txt", b"\xff\xfe\x81\xff", "인코딩"),
        ("a.pdf", b"not a pdf", "읽지 못했"),
        ("a.pdf", pdf(), "그림 PDF"),
        ("a.pdf", pdf(4), "3쪽까지"),
        ("a.pdf", pdf(password="x"), "암호"),
        ("a.txt", b"x" * (1024 * 1024 + 1), "1MB"),
        ("a.txt", b"x " * 15_000, "너무 깁니다"),
    ],
)
def test_bad_files(s, name, content, why):
    with pytest.raises(UploadError, match=why):
        add_document(s.store, s.cfg, "A", name, content, count=count)
    assert s.store.documents("A") == []


def test_reads_pdf_and_korean_encodings():
    assert "hello fund" in extract_text("a.PDF", text_pdf("hello fund"))
    assert extract_text("a.txt", "한글".encode("cp949")) == extract_text("a.md", "﻿한글".encode()) == "한글"


def test_owner_is_required_and_count_limited(s):
    with pytest.raises(UploadError, match="사용자"):
        add(s, "")
    for i in range(3):
        add(s, name=f"{i}.md")
    with pytest.raises(UploadError, match="3개까지"):
        add(s, name="더.md")


def test_path_in_name_is_dropped(s):
    add(s, name="../../etc/메모.md")
    assert s.store.documents("A")[0]["source"] == "upload:메모.md"


def test_ui_lists_and_deletes_my_documents(s, tmp_path):
    from streamlit.testing.v1 import AppTest

    import qchat.ui

    add(s, "local")
    add(s, "B", name="남의것.md")
    at = AppTest.from_file(str(Path(qchat.ui.__file__).with_name("app.py")), default_timeout=30)
    at.session_state["_cfg"] = ChatConfig(data_dir=tmp_path)
    at.session_state["_searcher"] = s
    at.run()
    at.radio(key="bot").set_value("finance").run()
    at.toggle(key="show_docs").set_value(True).run()
    buttons = [b for b in at.button if (b.key or "").startswith("del-")]
    assert not at.exception and len(buttons) == 1
    buttons[0].click().run()
    assert not at.exception and s.store.documents("local") == [] and len(s.store.documents("B")) == 1
