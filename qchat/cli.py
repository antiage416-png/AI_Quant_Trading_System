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
    llm = _demo_llm() if args.provider == "fake" else get_llm_client(cfg)
    store = ChatStore(cfg.chat_db_path)
    service = ChatService(Agent(llm, build_registry(), cfg), store)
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
    if reply.status == "error":
        print(f"오류: {reply.answer}", file=sys.stderr)
        return 1
    print(reply.answer if args.no_stream else "")
    if reply.citations:
        print("\n출처:")
        for c in reply.citations:
            print(f"- {c.get('tool') or c.get('title')} ({c.get('asof') or '기준일 없음'})")
    if args.trace:
        print(json.dumps(reply.recorder.steps, ensure_ascii=False, indent=1))
    u = reply.recorder.usage
    cost = "비용 미상" if reply.cost_usd is None else f"${reply.cost_usd:.5f}"
    tokens_in = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
    print(f"[대화 {reply.session_id} · 입력 {tokens_in} · 출력 {u.output_tokens} · {cost}]", file=sys.stderr)
    return 0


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
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
