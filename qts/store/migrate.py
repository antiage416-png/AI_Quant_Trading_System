"""구 local-py `data/state.json` → SQLite 일회성 이전 (`qts migrate-state <path>`).

state.json 구조: {"version": 1, "accounts": {user_id: {initial_capital, cash_balance, positions, orders, cycles,
risk, created_at}}}. 모든 계정을 **한 트랜잭션**으로 옮기고, 옮긴 뒤 건수·현금을 다시 읽어 대조한다.
대상 DB 에 같은 계정이 이미 있으면 기본은 멈춘다(--force 면 그 계정을 지우고 다시 옮긴다).
원본 state.json 은 읽기만 하고 고치지 않는다.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from .schema import connect, migrate
from .store import KST, StoreError, _check_sqlite_file, _dumps, now_iso

_ACCOUNT_TABLES = ("positions", "orders", "cycles", "risk_state", "snapshots", "cash")
_ORDER_KEYS = {"time", "symbol", "name", "action", "quantity", "price", "reason", "status", "cash_balance"}


def _cycle_stamp(raw: str, fallback: str) -> str:
    """원본 사이클 시각('YYYY-MM-DD HH:MM:SS', UTC) → KST ISO 초 단위."""
    try:
        dt = datetime.strptime(str(raw), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        return fallback
    return dt.astimezone(KST).isoformat(timespec="seconds")


def _load_state(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StoreError(f"state.json 을 읽을 수 없습니다: {exc}") from exc
    accounts = data.get("accounts") if isinstance(data, dict) else None
    if not isinstance(accounts, dict) or not accounts:
        raise StoreError("state.json 에 accounts 가 없습니다 — local-py 상태 파일이 맞는지 확인하세요.")
    return accounts, hashlib.sha256(raw).hexdigest()


def migrate_state_file(state_path: Path, db_path: Path, force: bool = False) -> dict:
    """state.json 의 모든 계정을 db_path 로 옮긴다. 계정별 이전 건수 요약을 돌려준다."""
    state_path = Path(state_path)
    db_path = Path(db_path)
    if not state_path.exists():
        raise StoreError(f"파일이 없습니다: {state_path}")
    accounts, digest = _load_state(state_path)
    _check_sqlite_file(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        migrate(conn)
        summary: dict[str, dict] = {}
        with conn:
            for user_id, acct in accounts.items():
                exists = conn.execute("SELECT 1 FROM cash WHERE user_id = ?", (user_id,)).fetchone()
                if exists and not force:
                    raise StoreError(f"DB 에 계정 '{user_id}' 가 이미 있습니다 — 덮어쓰려면 --force")
                if exists:
                    for table in _ACCOUNT_TABLES:
                        conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
                summary[user_id] = _migrate_account(conn, user_id, acct)
                conn.execute(
                    "INSERT INTO events (user_id, time, kind, detail) VALUES (?, ?, 'migrate_state', ?)",
                    (user_id, now_iso(), _dumps({"source": state_path.name, "sha256": digest, **summary[user_id]})),
                )
            _verify(conn, accounts)  # 커밋 전에 대조 — 실패하면 전체 롤백
        return summary
    finally:
        conn.close()


def _migrate_account(conn, user_id: str, acct: dict) -> dict:
    ts = now_iso()
    initial = float(acct.get("initial_capital") or 0)
    cash = float(acct.get("cash_balance", initial))
    conn.execute(
        "INSERT INTO cash (user_id, initial_capital, cash_balance, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (user_id, initial, cash, acct.get("created_at") or ts, ts),
    )

    n_pos = 0
    for symbol, p in (acct.get("positions") or {}).items():
        qty = int(p.get("quantity", 0))
        if qty <= 0:
            continue  # 원본도 수량 0 이하는 보유로 보지 않는다
        conn.execute(
            "INSERT INTO positions (user_id, symbol, name, quantity, avg_price, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, symbol, p.get("name") or "", qty, float(p.get("avg_price") or 0), ts),
        )
        n_pos += 1

    orders = acct.get("orders") or []
    for o in orders:
        filled = o.get("status") == "filled"
        qty = int(o.get("quantity") or 0)
        conn.execute(
            "INSERT INTO orders (user_id, symbol, name, side, qty, price, status, filled_qty, avg_fill_price,"
            " fill_source, origin, reason, cash_balance, extra, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'paper', 'migrated', ?, ?, ?, ?, ?)",
            (
                user_id,
                o["symbol"],
                o.get("name") or "",
                o["action"],
                qty,
                float(o.get("price") or 0),
                o.get("status") or "",
                qty if filled else 0,
                float(o.get("price") or 0) if filled else None,
                str(o.get("reason") or ""),
                o.get("cash_balance"),
                _dumps({k: v for k, v in o.items() if k not in _ORDER_KEYS}),
                o.get("time") or ts,
                o.get("time") or ts,
            ),
        )

    cycles = acct.get("cycles") or []
    for i, c in enumerate(cycles, start=1):
        stamp = _cycle_stamp(c.get("time"), datetime.now(KST).isoformat(timespec="seconds"))
        cycle_id = f"{stamp}#m{i}"  # m = migrated. 같은 초에 여러 사이클이 있어도 겹치지 않게 순번을 붙인다
        payload = {**c, "cycle_id": cycle_id}
        conn.execute(
            "INSERT INTO cycles (user_id, cycle_id, time, mode, dry_run, payload, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                cycle_id,
                str(c.get("time") or ""),
                (c.get("settings") or {}).get("mode"),
                1 if c.get("dry_run") else 0,
                _dumps(payload),
                ts,
            ),
        )

    risk = acct.get("risk") or {}
    for key, value in risk.items():
        conn.execute(
            "INSERT INTO risk_state (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, key, _dumps(value), ts),
        )
    return {"positions": n_pos, "orders": len(orders), "cycles": len(cycles), "risk_keys": len(risk), "cash": cash}


def _verify(conn, accounts: dict) -> None:
    """옮긴 결과를 다시 읽어 원본과 건수·현금이 같은지 확인한다."""
    for user_id, acct in accounts.items():
        row = conn.execute("SELECT cash_balance FROM cash WHERE user_id = ?", (user_id,)).fetchone()
        if abs(float(row["cash_balance"]) - float(acct.get("cash_balance", acct.get("initial_capital") or 0))) > 1e-6:
            raise StoreError(f"이전 검증 실패: '{user_id}' 현금 불일치")
        for table, expected in (("orders", len(acct.get("orders") or [])), ("cycles", len(acct.get("cycles") or []))):
            got = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?", (user_id,)).fetchone()[0]
            if got != expected:
                raise StoreError(f"이전 검증 실패: '{user_id}' {table} {got}건 ≠ 원본 {expected}건")
