"""qchat 명령줄: qchat ask --bot advisor|finance "질문"."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .engine.agent import Agent
from .engine.context import BOTS
from .engine.service import ChatService
from .llm import get_llm_client
from .llm.fake import FakeLLMClient, text_turn, tool_turn
from .masking import mask
from .store import ChatStore, ConversationNotFound
from .tools.demo import build_registry


def _demo_llm() -> FakeLLMClient:
    """키 없이 루프를 확인하는 각본: 도구 2개 호출 → 답변."""
    return FakeLLMClient(
        [
            tool_turn(("echo_time", {}), ("add_numbers", {"numbers": [1, 2, 3]})),
            text_turn("가짜 LLM 시연입니다. 도구 echo_time 과 add_numbers 를 불렀고 합계는 6입니다."),
        ]
    )


def cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config()
    store = ChatStore(cfg.chat_db_path)
    opened: list = []

    def get_searcher():
        from .rag.search import open_searcher

        if not opened:
            opened.append(open_searcher())
        return opened[0]

    if args.provider == "fake":
        service = ChatService(Agent(_demo_llm(), build_registry(), cfg), store)
    else:
        from .app import build_service

        service = build_service(args.bot, get_llm_client(cfg), cfg, store, get_searcher)
    reply = None
    try:
        # 신원(user_id)은 설정에서만 온다 — 명령 인자로 받지 않는다
        for ev in service.stream(cfg.user_id, args.bot, args.question, args.session):
            if ev["type"] == "reply":
                reply = ev["reply"]
            elif ev["type"] == "tool":
                print(f"· 도구 {ev['name']} 조회", file=sys.stderr)
            elif not args.no_stream:
                print("\n[답변을 다시 씁니다]" if ev["type"] == "reset" else ev["text"], end="", flush=True)
    except ConversationNotFound as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    finally:
        store.close()
        for s in opened:
            s.store.close()
    if reply.status == "error":
        print(f"오류: {reply.answer}", file=sys.stderr)
        return 1
    print(reply.answer if args.no_stream else "")
    if reply.citations:
        print("\n출처:")
        for c in reply.citations:
            if c["type"] == "tool" and c["source"].get("cycle_id"):
                c = c | {"tool": f"{c['tool']} · 사이클 {c['source']['cycle_id']}"}
            name = c.get("tool") or f"[{c['n']}] {c['title']} > {c['section']}"
            print(f"- {name} ({c.get('asof') or '기준일 미상'})")
    if args.trace:
        print(json.dumps(reply.recorder.steps, ensure_ascii=False, indent=1))
    u = reply.recorder.usage
    cost = "비용 미상" if reply.cost_usd is None else f"${reply.cost_usd:.5f}"
    tokens_in = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
    print(f"[대화 {reply.session_id} · 입력 {tokens_in} · 출력 {u.output_tokens} · {cost}]", file=sys.stderr)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .rag.config import load_rag_config
    from .rag.embed import get_embedder, token_counter
    from .rag.ingest import ingest_corpus
    from .rag.store import RagStore

    cfg = load_rag_config()
    store = RagStore(cfg.data_dir, get_embedder(cfg, args.embedder), cfg.raw["domain"])
    try:
        r = ingest_corpus(
            store,
            cfg,
            token_counter(cfg.raw["tokenizer"]),
            rebuild=args.rebuild,
            log=lambda m: print(m, file=sys.stderr, flush=True),
        )
    finally:
        store.close()
    print(f"문서 {r['documents']}개 · 청크 {r['chunks']}개 · 백업 {r['backup']}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from .rag.search import open_searcher

    s = open_searcher(embedder=args.embedder)
    try:
        hits = s.search(args.query, args.k, mode=args.mode, min_score=args.min_score)
    finally:
        s.store.close()
    for i, h in enumerate(hits, 1):
        kw = "-" if h.score_bm25 is None else f"{h.score_bm25:.1f}"
        print(f"[{i}] {h.title} > {h.section_path} ({h.as_of}) vec={h.score_vec:.3f} bm25={kw} rrf={h.rrf:.4f}")
        print(f"    {h.chunk_id}  {' '.join(h.body.split())[:120]}")
    if not hits:
        print("자료 없음")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.target == "retrieval":
        from .eval.retrieval import main as run
    elif args.target == "advisor":
        from .eval.advisor import main as run
    elif args.target == "products":
        from .eval.products import main as run
    elif args.target == "paths":
        from .eval.paths import main as run
    else:
        from .eval.answer import main as run
    return run(args)


def cmd_collect(args: argparse.Namespace) -> int:
    from .products.collect import CollectError, import_funds
    from .products.store import ProductStore

    store = ProductStore(load_config().data_dir / "products.db")
    try:
        print(f"펀드 {import_funds(store, args.file)}개")
    except (CollectError, OSError) as e:
        print(f"오류: {mask(str(e))}", file=sys.stderr)
        return 1
    finally:
        store.close()
    return 0


def cmd_rates(args: argparse.Namespace) -> int:
    """금융감독원 API 를 불러 보여만 준다(저장하지 않음). LLM 은 쓰지 않는다."""
    from .products.collect import CollectError, api_fetch, fetch_products, load_products_config

    cfg = load_products_config()
    try:
        s = fetch_products(api_fetch(cfg), cfg["groups"], [args.kind])
    except CollectError as e:
        print(f"오류: {mask(str(e))}", file=sys.stderr)
        return 1
    total, rows = s.search_products(args.kind, months=args.months, limit=10)
    s.close()
    print(f"{total}건 중 {len(rows)}건 (기본금리순, 출처: 금융상품통합비교공시시스템(금융감독원) 금융회사 상품정보)")
    for r in rows:
        print(f"{r['company']} {r['name']} {r['months']}개월 기본 {r['rate']}% 최고 {r['rate_max']}%")
    return 0


def cmd_docs(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .rag.config import load_rag_config
    from .rag.embed import get_embedder
    from .rag.store import RagError, RagStore
    from .rag.upload import UploadError, add_document

    cfg, user = load_rag_config(), load_config().user_id
    store = RagStore(cfg.data_dir, get_embedder(cfg), cfg.raw["domain"])
    try:
        if args.action == "add":
            f = Path(args.file)
            r = add_document(store, cfg, user, f.name, f.read_bytes())
            print(f"{f.name}: 청크 {r['chunks']}개 · {r['document_id']}")
        elif args.action == "list":
            for d in store.documents(user):
                print(f"{d['document_id']}  {d['title']}  청크 {d['n_chunks']}개")
        elif not store.delete_document(args.document_id, owner=user):
            raise UploadError("그런 문서가 없습니다")
        else:
            print("지웠습니다")
    except (UploadError, RagError, OSError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    finally:
        store.close()
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    app = Path(__file__).with_name("ui") / "app.py"
    # 내 컴퓨터에서만 열리고, 사용 통계를 보내지 않는다
    opts = ["--server.address=localhost", "--browser.gatherUsageStats=false"]
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *opts])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qchat", description="투자 비서·금융 상담 챗봇")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ask", help="질문 하나에 답한다")
    p.add_argument("question")
    p.add_argument("--bot", choices=sorted(BOTS), required=True)
    p.add_argument("--session", help="이어갈 대화 ID")
    p.add_argument("--provider", choices=["fake"], help="fake = 키 없이 시연(정해진 답변)")
    p.add_argument("--no-stream", action="store_true", help="답변이 끝난 뒤 한 번에 출력")
    p.add_argument("--trace", action="store_true", help="단계별 기록 출력")
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("ingest", help="코퍼스를 수집해 색인한다")
    p.add_argument("--embedder", choices=["bge-m3", "e5"])
    p.add_argument("--rebuild", action="store_true", help="벡터 색인을 지우고 다시 만든다")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("search", help="문서 검색 결과를 본다")
    p.add_argument("query")
    p.add_argument("-k", type=int)
    p.add_argument("--embedder", choices=["bge-m3", "e5"])
    p.add_argument("--mode", choices=["rrf", "vector", "bm25"], default="rrf")
    p.add_argument("--min-score", type=float)
    p.set_defaults(func=cmd_search)
    p = sub.add_parser("eval", help="평가를 실행한다")
    ev = p.add_subparsers(dest="target", required=True)
    e = ev.add_parser("retrieval", help="검색 평가")
    e.add_argument("--embedder", choices=["bge-m3", "e5"])
    e.add_argument("--misses", action="store_true", help="못 찾은 질문을 보여 준다")
    e = ev.add_parser("answer", help="답변 평가(실제 LLM 호출, 비용 발생)")
    e.add_argument("--limit", type=int, help="앞에서부터 이만큼만")
    e = ev.add_parser("paths", help="금융 상담 경로 비교(실제 LLM 호출, 비용 발생)")
    e.add_argument("--limit", type=int, help="앞에서부터 이만큼만")
    e = ev.add_parser("products", help="상품 조회 평가(가짜 자료, 실제 LLM 호출, 비용 발생)")
    e.add_argument("--limit", type=int, help="앞에서부터 이만큼만")
    e = ev.add_parser("advisor", help="투자 비서 평가(Mock DB, 실제 LLM 호출, 비용 발생)")
    e.add_argument("--limit", type=int, help="앞에서부터 이만큼만")
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("collect", help="펀드 자료(CSV)를 모은다")
    p.add_argument("target", choices=["funds"])
    p.add_argument("--file", required=True, help="CSV 파일")
    p.set_defaults(func=cmd_collect)
    p = sub.add_parser("rates", help="예금·적금 금리를 금융감독원 API 로 바로 조회한다(저장하지 않음)")
    p.add_argument("kind", choices=["deposit", "saving"])
    p.add_argument("--months", type=int, default=12)
    p.set_defaults(func=cmd_rates)
    p = sub.add_parser("docs", help="내 문서 올리기·목록·삭제")
    d = p.add_subparsers(dest="action", required=True)
    d.add_parser("add", help="문서를 올린다(md·txt·pdf)").add_argument("file")
    d.add_parser("list", help="내 문서 목록")
    d.add_parser("delete", help="내 문서를 지운다").add_argument("document_id")
    p.set_defaults(func=cmd_docs)
    p = sub.add_parser("ui", help="Streamlit 화면을 연다")
    p.set_defaults(func=cmd_ui)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
