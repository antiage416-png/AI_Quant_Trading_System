"""Streamlit 화면 (결정 C7): 채팅 + 출처 패널 + 과정 보기 + 대화 목록. 실행: qchat ui"""

from __future__ import annotations

import json

import streamlit as st

from qchat.app import BOT_LABELS, ENABLED_BOTS, build_service
from qchat.config import load_config
from qchat.engine import nostore
from qchat.llm import get_llm_client
from qchat.store import ChatStore, ConversationNotFound

st.set_page_config(page_title="qchat", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="검색 모델을 준비하고 있습니다…")
def get_searcher():
    """Qdrant 로컬 모드는 한 프로세스에서 한 번만 열 수 있어 화면 전체가 같이 쓴다."""
    from qchat.rag.search import open_searcher

    return open_searcher()


def llm_client(cfg):
    factory = st.session_state.get("_llm_factory")  # 테스트에서 가짜 LLM 을 넣는 자리
    return factory() if factory else get_llm_client(cfg)


def searcher():
    return st.session_state.get("_searcher") or get_searcher()


cfg = st.session_state.get("_cfg") or load_config()
user = cfg.user_id  # 신원은 설정에서만 온다
store = ChatStore(cfg.chat_db_path)
ss = st.session_state
ss.setdefault("session_id", None)
ss.setdefault("live", {})  # 저장하지 않는 답변(실시간 금리): 메시지 id → 글. 이 화면에서만 산다
ss.setdefault("focus", None)  # 출처를 보여 줄 메시지 id


def new_chat() -> None:
    ss.session_id = ss.focus = None


def my_documents() -> None:
    """나만 검색할 수 있는 문서. 올린 글은 이 컴퓨터에만 저장되지만, 답변을 만들 때 인용한 부분은 LLM 에 전달된다."""
    from qchat.rag.store import RagError
    from qchat.rag.upload import UploadError, add_document

    st.caption("올린 문서는 나만 검색합니다. 답변에 쓰인 부분은 LLM 제공자에게 전달됩니다.")
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("md · txt · pdf", type=["md", "txt", "pdf"], accept_multiple_files=True)
        sent = st.form_submit_button("올리기")
    if sent:
        for f in files:
            try:
                with st.spinner(f"{f.name} 을 읽고 있습니다…"):
                    r = add_document(
                        searcher().store, searcher().cfg, user, f.name, f.getvalue(), count=ss.get("_count")
                    )
                st.success(f"{f.name}: 조각 {r['chunks']}개")
            except (UploadError, RagError) as e:
                st.error(str(e))
    if not st.toggle("목록 보기", key="show_docs"):  # 목록을 볼 때만 검색 저장소를 연다
        return
    rag = searcher().store

    def remove(document_id: str) -> None:
        rag.delete_document(document_id, owner=user)

    for d in rag.documents(user):
        a, b = st.columns([4, 1])
        a.write(d["title"])
        b.button("삭제", key=f"del-{d['document_id']}", on_click=remove, args=(d["document_id"],), type="tertiary")


# ── 왼쪽: 봇·대화 목록 ──────────────────────────────────────────────────
with st.sidebar:
    st.title("qchat")
    bot = st.radio("챗봇", ENABLED_BOTS, format_func=BOT_LABELS.get, key="bot", on_change=new_chat)
    st.button("새 대화", on_click=new_chat, use_container_width=True, icon=":material/add:")
    st.caption("지난 대화")
    for c in store.list_conversations(user, bot):
        if st.button(c["title"], key=f"conv-{c['id']}", use_container_width=True, type="tertiary"):
            ss.session_id, ss.focus = c["id"], None

    if bot == "finance":
        with st.expander("내 문서", icon=":material/upload_file:"):
            my_documents()

messages = []
if ss.session_id:
    try:
        store.get_conversation(user, ss.session_id, bot)
        messages = store.messages(user, ss.session_id)
    except ConversationNotFound:
        new_chat()

chat, side = st.columns([3, 2], gap="large")


def show_meta(m: dict) -> None:
    cols = st.columns(2)
    if m["citations"] and cols[0].button(f"출처 {len(m['citations'])}개", key=f"src-{m['id']}", type="tertiary"):
        ss.focus = m["id"]
    with cols[1].popover("과정 보기"):
        cost = "비용 미상" if m["cost_usd"] is None else f"${m['cost_usd']:.4f}"
        st.caption(f"{m['model']} · 출력 {m['output_tokens']}토큰 · {cost}")
        st.json(store.trace(user, m["id"]), expanded=1)


# ── 가운데: 대화 ────────────────────────────────────────────────────────
question = st.chat_input("무엇이 궁금하세요?")
with chat:
    if not messages and not question:
        st.subheader(BOT_LABELS[bot])
        st.caption("왼쪽에서 챗봇을 고르고 아래에 질문을 입력하세요. 종목을 사거나 팔라고 권하지 않습니다.")
    for m in messages:
        with st.chat_message(m["role"]):
            if m["status"] == "error":
                st.error(m["content"])
            else:
                st.markdown(ss.live.get(m["id"], m["content"]).replace("$", "\\$"))
            if m["role"] == "assistant":
                show_meta(m)
    if question:
        with st.chat_message("user"):
            st.markdown(question.replace("$", "\\$"))
        with st.chat_message("assistant"):
            box, status, text = st.empty(), st.empty(), ""
            status.caption("자료를 찾고 있습니다…")
            service = build_service(bot, llm_client(cfg), cfg, store, searcher)
            for ev in service.stream(user, bot, question, ss.session_id):
                if ev["type"] == "delta":
                    text += ev["text"]
                    status.empty()
                elif ev["type"] == "reset":  # 검사에서 걸린 답을 지우고 다시 쓴다
                    text = ""
                    status.caption("답변을 다시 확인하고 있습니다…")
                elif ev["type"] == "tool":
                    status.caption(f"조회 중: {ev['name']}")
                elif ev["type"] == "reply":
                    ss.session_id, ss.focus = ev["reply"].session_id, ev["reply"].message_id
                    if nostore.used(ev["reply"].recorder) and ev["reply"].status == "ok":
                        ss.live[ev["reply"].message_id] = ev["reply"].answer
                box.markdown(text.replace("$", "\\$"))
        store.close()
        st.rerun()

# ── 오른쪽: 출처 ────────────────────────────────────────────────────────
with side:
    answers = [m for m in messages if m["role"] == "assistant"]
    shown = next((m for m in answers if m["id"] == ss.focus), answers[-1] if answers else None)
    docs = [c for c in shown["citations"] if c["type"] == "doc"] if shown else []
    tools = [c for c in shown["citations"] if c["type"] == "tool"] if shown else []
    if docs:
        st.subheader("출처")
        bodies = searcher().store.get_chunks([c["id"] for c in docs], user)
        for c in docs:
            with st.expander(f"[{c['n']}] {c['title']}"):
                st.caption(f"{c['section']} · 기준일 {c['asof'] or '미상'}")
                st.markdown(bodies[c["id"]]["body"] if c["id"] in bodies else "원문이 삭제됐거나 다시 수집됐습니다.")
    if tools:
        st.subheader("조회한 데이터")
        for i, c in enumerate(tools):
            with st.expander(f"{c['tool']} · {c.get('asof') or '시각 없음'}", expanded=i == 0):
                out = c.get("output") or {}
                if out.get("summary"):
                    st.write(out["summary"])
                data = out.get("data")
                rows = data if isinstance(data, list) else next((v for v in (data or {}).values() if isinstance(v, list)), None)  # fmt: skip
                if rows and isinstance(rows[0], dict):
                    st.dataframe(
                        [{k: v if isinstance(v, int | float | str | bool | None) else json.dumps(v, ensure_ascii=False) for k, v in r.items()} for r in rows],
                        hide_index=True,
                    )  # fmt: skip
                with st.popover("원본 JSON"):
                    st.json(out or c)
store.close()
