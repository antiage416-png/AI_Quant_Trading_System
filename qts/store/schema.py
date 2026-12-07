"""SQLite 스키마와 마이그레이션 (PRD §4.9, D2).

마이그레이션은 버전 순서대로 한 번씩만 적용한다(`schema_version` 테이블).
새 칼럼·테이블은 MIGRATIONS 끝에 새 버전으로 추가하고, 이미 배포된 버전은 고치지 않는다.
금액 칼럼은 M0에서 원본(local-py) 동작을 그대로 유지하려고 REAL 이다. 실거래 장부의 Decimal
전환은 주문 계층(M4)에서 다룬다.
"""

from __future__ import annotations

import sqlite3

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE cash (
            user_id         TEXT PRIMARY KEY,
            initial_capital REAL NOT NULL,
            cash_balance    REAL NOT NULL CHECK (cash_balance >= 0),
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );

        CREATE TABLE positions (
            user_id    TEXT NOT NULL,
            symbol     TEXT NOT NULL,
            name       TEXT NOT NULL DEFAULT '',
            quantity   INTEGER NOT NULL CHECK (quantity > 0),
            avg_price  REAL NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, symbol)
        );

        CREATE TABLE orders (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         TEXT NOT NULL,
            client_order_id TEXT UNIQUE,
            kis_order_no    TEXT,
            symbol          TEXT NOT NULL,
            name            TEXT NOT NULL DEFAULT '',
            side            TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
            qty             INTEGER NOT NULL,
            limit_price     REAL,
            price           REAL NOT NULL,
            status          TEXT NOT NULL,
            filled_qty      INTEGER NOT NULL DEFAULT 0,
            avg_fill_price  REAL,
            slippage_pct    REAL,
            fill_source     TEXT,
            origin          TEXT NOT NULL DEFAULT 'auto',
            reason          TEXT NOT NULL DEFAULT '',
            cash_balance    REAL,
            cycle_id        TEXT,
            extra           TEXT NOT NULL DEFAULT '{}',
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );
        CREATE INDEX ix_orders_user_time ON orders (user_id, created_at);
        CREATE INDEX ix_orders_cycle ON orders (cycle_id);

        CREATE TABLE cycles (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    TEXT NOT NULL,
            cycle_id   TEXT NOT NULL UNIQUE,
            time       TEXT NOT NULL,
            mode       TEXT,
            dry_run    INTEGER NOT NULL DEFAULT 0,
            payload    TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX ix_cycles_user ON cycles (user_id, id);

        CREATE TABLE risk_state (
            user_id    TEXT NOT NULL,
            key        TEXT NOT NULL,
            value      TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, key)
        );

        CREATE TABLE snapshots (
            user_id        TEXT NOT NULL,
            date           TEXT NOT NULL,
            cash           REAL NOT NULL,
            holdings_value REAL NOT NULL,
            total_equity   REAL NOT NULL,
            positions      TEXT NOT NULL,
            risk           TEXT NOT NULL DEFAULT '{}',
            created_at     TEXT NOT NULL,
            PRIMARY KEY (user_id, date)
        );

        CREATE TABLE events (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            time    TEXT NOT NULL,
            kind    TEXT NOT NULL,
            detail  TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX ix_events_user ON events (user_id, id);
        """,
    ),
    (
        2,
        # M4 주문 계층(PRD F-O1~F-O7, §4.9). live 주문은 상태 기계 대문자 상태(PENDING…)를 쓰고,
        # paper 가상 장부 행은 기존 소문자(filled/skipped)를 그대로 둔다(queries.py 가 읽을 때 맞춘다).
        """
        ALTER TABLE orders ADD COLUMN environment TEXT NOT NULL DEFAULT 'paper';
        ALTER TABLE orders ADD COLUMN org_no TEXT;
        ALTER TABLE orders ADD COLUMN ref_price REAL;
        ALTER TABLE orders ADD COLUMN signal_price REAL;
        ALTER TABLE orders ADD COLUMN message TEXT NOT NULL DEFAULT '';
        ALTER TABLE orders ADD COLUMN reject_code TEXT;
        ALTER TABLE orders ADD COLUMN holdings_before INTEGER;
        ALTER TABLE orders ADD COLUMN submitted_at TEXT;
        ALTER TABLE orders ADD COLUMN broker_time TEXT;
        ALTER TABLE orders ADD COLUMN last_checked_at TEXT;
        ALTER TABLE orders ADD COLUMN lookup TEXT;
        CREATE INDEX ix_orders_status ON orders (user_id, environment, status);
        """,
    ),
    (
        3,
        # M7-A 리밸런싱 코어. 주문은 orders.cycle_id = 'rebalance#<id>' 로 잇는다. after 는 체결이 끝난 뒤에만 채운다.
        """
        CREATE TABLE rebalance_runs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id       TEXT NOT NULL,
            environment   TEXT NOT NULL,
            trigger       TEXT NOT NULL,
            status        TEXT NOT NULL,
            method        TEXT NOT NULL,
            capital       REAL NOT NULL,
            nav           REAL NOT NULL,
            max_drift_pct REAL NOT NULL,
            before        TEXT NOT NULL,
            target        TEXT NOT NULL,
            after         TEXT,
            plan          TEXT NOT NULL,
            note          TEXT NOT NULL DEFAULT '',
            created_at    TEXT NOT NULL,
            approved_at   TEXT,
            finished_at   TEXT,
            updated_at    TEXT NOT NULL
        );
        CREATE INDEX ix_rebalance_user ON rebalance_runs (user_id, environment, status);
        """,
    ),
]

LATEST_VERSION = MIGRATIONS[-1][0]


def connect(path) -> sqlite3.Connection:
    """WAL 모드 연결. 쓰기는 호출자가 `with conn:` 트랜잭션으로 묶는다."""
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def current_version(conn: sqlite3.Connection) -> int:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)")
    row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
    return int(row[0] or 0)


def migrate(conn: sqlite3.Connection) -> int:
    """아직 적용하지 않은 마이그레이션을 버전마다 하나의 트랜잭션으로 적용한다. 적용 후 버전을 돌려준다."""
    version = current_version(conn)
    conn.commit()
    for target, script in MIGRATIONS:
        if target <= version:
            continue
        # executescript 는 자체 COMMIT 을 하므로 BEGIN…COMMIT 을 스크립트 안에 넣어 원자적으로 적용한다.
        try:
            conn.executescript(
                "BEGIN;\n"
                + script
                + f"\nINSERT INTO schema_version (version, applied_at) VALUES ({int(target)}, datetime('now'));"
                + "\nCOMMIT;"
            )
        except sqlite3.Error:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = target
    return version
