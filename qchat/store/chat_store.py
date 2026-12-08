# 출처: lumina-invest app/routes/conversations.py @ 3459717 (소유자 확인 패턴: 남의 대화는 '없음'으로 응답)
# 변경: SQLite, 봇 구분, 메시지 상태(ok|error)·토큰·비용·trace 추가.
"""대화 저장 — data/chat.db (PRD §3.4). 트레이딩 DB 와 별도 파일이다."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ..llm.base import Usage

MIGRATIONS = [
    """
    CREATE TABLE conversations (
        id TEXT PRIMARY KEY, user_id TEXT NOT NULL, bot TEXT NOT NULL, title TEXT NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
    );
    CREATE INDEX idx_conversations_owner ON conversations (user_id, bot, updated_at);
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        turn_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'error')),
        citations TEXT NOT NULL DEFAULT '[]', tool_calls TEXT NOT NULL DEFAULT '[]',
        model TEXT, input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER, cache_write_tokens INTEGER,
        cost_usd REAL, created_at TEXT NOT NULL,
        UNIQUE (turn_id, role)
    );
    CREATE INDEX idx_messages_conversation ON messages (conversation_id, id);
    CREATE TABLE traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
        steps TEXT NOT NULL, created_at TEXT NOT NULL
    );
    """,
    "ALTER TABLE messages ADD COLUMN prompt_version TEXT;",
]


class ConversationNotFound(LookupError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ChatStore:
    """모든 조회·저장이 user_id 를 받아 소유자를 확인한다."""

    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        for n, sql in enumerate(MIGRATIONS[version:], version + 1):
            self.conn.executescript(f"BEGIN; {sql} PRAGMA user_version = {n}; COMMIT;")

    def close(self) -> None:
        self.conn.close()

    # ── 대화 ────────────────────────────────────────────────────────────
    def create_conversation(self, user_id: str, bot: str, title: str) -> str:
        cid, now = uuid.uuid4().hex, _now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)", (cid, user_id, bot, title[:60], now, now)
            )
        return cid

    def get_conversation(self, user_id: str, cid: str, bot: str | None = None) -> dict:
        r = self.conn.execute("SELECT * FROM conversations WHERE id = ? AND user_id = ?", (cid, user_id)).fetchone()
        if r is None or (bot is not None and r["bot"] != bot):
            raise ConversationNotFound("대화를 찾을 수 없습니다.")
        return dict(r)

    def list_conversations(self, user_id: str, bot: str, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM conversations WHERE user_id = ? AND bot = ? ORDER BY updated_at DESC LIMIT ?",
            (user_id, bot, limit),
        )
        return [dict(r) for r in rows]

    # ── 메시지 ──────────────────────────────────────────────────────────
    def add_user_message(self, user_id: str, cid: str, content: str) -> str:
        self.get_conversation(user_id, cid)
        turn_id, now = uuid.uuid4().hex, _now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO messages (conversation_id, turn_id, role, content, created_at) VALUES (?, ?, 'user', ?, ?)",
                (cid, turn_id, content, now),
            )
            self.conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
        return turn_id

    def add_assistant_message(
        self,
        user_id: str,
        cid: str,
        turn_id: str,
        content: str,
        *,
        status: str,
        model: str,
        usage: Usage,
        cost_usd: float | None,
        citations: list[dict],
        tool_calls: list[dict],
        steps: list[dict],
        prompt_version: str | None = None,
    ) -> int:
        self.get_conversation(user_id, cid)
        now = _now()
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO messages (conversation_id, turn_id, role, content, status, citations, tool_calls, model,"
                " input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd, created_at,"
                " prompt_version) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    turn_id,
                    content,
                    status,
                    json.dumps(citations, ensure_ascii=False),
                    json.dumps(tool_calls, ensure_ascii=False),
                    model,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cache_read_tokens,
                    usage.cache_write_tokens,
                    cost_usd,
                    now,
                    prompt_version,
                ),
            )
            self.conn.execute(
                "INSERT INTO traces (message_id, steps, created_at) VALUES (?, ?, ?)",
                (cur.lastrowid, json.dumps(steps, ensure_ascii=False), now),
            )
            self.conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
        return int(cur.lastrowid)

    def history(self, user_id: str, cid: str, turns: int = 8) -> list[dict]:
        """최근 turns 턴(오래된 것부터). 답변이 ok 인 턴만 — 실패한 턴은 질문까지 뺀다."""
        self.get_conversation(user_id, cid)
        rows = self.conn.execute(
            "SELECT u.content AS q, a.content AS a FROM messages a"
            " JOIN messages u ON u.turn_id = a.turn_id AND u.role = 'user' AND u.conversation_id = a.conversation_id"
            " WHERE a.conversation_id = ? AND a.role = 'assistant' AND a.status = 'ok' ORDER BY u.id DESC LIMIT ?",
            (cid, turns),
        ).fetchall()
        out: list[dict] = []
        for r in reversed(rows):
            out += [{"role": "user", "content": r["q"]}, {"role": "assistant", "content": r["a"]}]
        return out

    def messages(self, user_id: str, cid: str) -> list[dict]:
        self.get_conversation(user_id, cid)
        rows = self.conn.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (cid,))
        return [
            dict(r) | {"citations": json.loads(r["citations"]), "tool_calls": json.loads(r["tool_calls"])} for r in rows
        ]

    def trace(self, user_id: str, message_id: int) -> list[dict]:
        r = self.conn.execute(
            "SELECT t.steps FROM traces t JOIN messages m ON m.id = t.message_id"
            " JOIN conversations c ON c.id = m.conversation_id WHERE m.id = ? AND c.user_id = ?",
            (message_id, user_id),
        ).fetchone()
        if r is None:
            raise ConversationNotFound("기록을 찾을 수 없습니다.")
        return json.loads(r["steps"])
