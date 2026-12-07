# 출처: lumina-invest local-py/lumina_local/store.py @ 3459717
# 변경: data/state.json(JSON 파일 한 개) → SQLite(WAL). 공개 메서드 이름·인자·반환 모양은 유지해
#       risk_guard·auto_trade·cli 가 그대로 동작하게 했다. 주문·사이클 보관 개수 제한(1,000/50)은 없앴다.
"""상태 저장소 — 현금·보유·주문·사이클 로그·위험 상태·스냅샷·감사 로그를 SQLite 한 파일에 둔다.

쓰기 규칙
  - 체결(execute_trade)은 현금·보유·주문 기록을 **한 트랜잭션**으로 쓴다(중간에 죽어도 장부가 어긋나지 않음).
  - 위험 상태(store.risk)는 원본처럼 메모리 dict 를 고친 뒤 save() 로 저장한다(risk_guard 호환).
  - 한 번에 한 프로세스만 쓴다는 전제(로컬 단일 프로세스)는 원본과 같다. WAL 이라 읽기는 동시에 해도 된다.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .schema import connect, migrate

KST = timezone(timedelta(hours=9))
SQLITE_MAGIC = b"SQLite format 3\x00"


class StoreError(Exception):
    pass


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _empty_risk() -> dict:
    return {"kill_switch": False, "halt_reason": "", "slots": {}, "orders_count": {}, "day_start_equity": {}}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _check_sqlite_file(path: Path) -> None:
    """이미 있는 파일이 SQLite 가 아니면(예: 구 state.json) 덮어쓰지 않고 멈춘다."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as fh:
        head = fh.read(len(SQLITE_MAGIC))
    if head != SQLITE_MAGIC:
        raise StoreError(
            f"{path} 는 SQLite 파일이 아닙니다. 구 state.json 이면 `qts migrate-state {path}` 로 옮기세요."
        )


class Store:
    def __init__(self, path: Path, user_id: str, initial_capital: float):
        self.path = Path(path)
        self.user_id = user_id
        self.initial_capital = float(initial_capital)
        _check_sqlite_file(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = connect(self.path)
        migrate(self.conn)
        self._ensure_account()
        self._risk: dict = self._load_risk()

    # ── 연결 ────────────────────────────────────────────────────────────
    def close(self) -> None:
        conn = getattr(self, "conn", None)
        if conn is not None:
            conn.close()
            self.conn = None

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ensure_account(self) -> None:
        with self.conn:
            ts = now_iso()
            self.conn.execute(
                "INSERT OR IGNORE INTO cash (user_id, initial_capital, cash_balance, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (self.user_id, self.initial_capital, self.initial_capital, ts, ts),
            )

    def _read_risk_rows(self) -> dict:
        rows = self.conn.execute("SELECT key, value FROM risk_state WHERE user_id = ?", (self.user_id,))
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def _load_risk(self) -> dict:
        rows = self._read_risk_rows()
        self._risk_base = json.loads(_dumps(rows))  # 마지막으로 DB 와 맞춘 값(내가 바꾼 키를 가려내는 기준)
        return {**_empty_risk(), **rows}

    def _dirty_risk(self) -> tuple[dict, set[str]]:
        """(이 프로세스가 바꾼 키 → 값, 지운 키). 기본값 그대로인 키는 바꾼 것으로 보지 않는다."""
        base = {**_empty_risk(), **self._risk_base}
        cur = json.loads(_dumps(self._risk))
        missing = object()
        return {k: v for k, v in cur.items() if base.get(k, missing) != v}, set(self._risk_base) - set(cur)

    def refresh_risk(self) -> None:
        """다른 프로세스가 바꾼 위험 상태(kill·live disable 등)를 다시 읽는다. 내가 바꾸고 아직 저장하지 않은 키는 둔다."""
        dirty, removed = self._dirty_risk()
        rows = self._read_risk_rows()
        fresh = {**_empty_risk(), **rows}
        fresh.update({k: self._risk[k] for k in dirty})
        for k in removed:
            fresh.pop(k, None)
        self._risk_base = json.loads(_dumps({k: v for k, v in rows.items() if k not in dirty}))
        self._risk.clear()
        self._risk.update(fresh)

    # ── 저장 ────────────────────────────────────────────────────────────
    def save(self) -> None:
        """이 프로세스가 바꾼 위험 상태 키만 risk_state 에 반영한다(한 트랜잭션).

        통째로 덮어쓰면 실행 중인 run-day 가 다른 터미널의 `qts kill`·`qts live disable` 을 되돌려 버린다(M6 수정).
        """
        ts = now_iso()
        dirty, removed = self._dirty_risk()
        with self.conn:
            # 바뀐 키가 없어도 쓰기 가능 여부를 확인한다(F-R5: 저장소를 쓸 수 없으면 주문 금지).
            self.conn.execute("UPDATE cash SET updated_at = updated_at WHERE user_id = ?", (self.user_id,))
            self.conn.executemany(
                "DELETE FROM risk_state WHERE user_id = ? AND key = ?", [(self.user_id, k) for k in removed]
            )
            self.conn.executemany(
                "INSERT INTO risk_state (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT (user_id, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                [(self.user_id, k, _dumps(v), ts) for k, v in dirty.items()],
            )
        self._risk_base = {**{k: v for k, v in self._risk_base.items() if k not in removed}, **dirty}

    def reset(self) -> None:
        """장부 초기화: 보유·주문·사이클·위험 상태·스냅샷을 지우고 현금을 초기 자본으로. 감사 로그는 남긴다."""
        ts = now_iso()
        with self.conn:
            for table in ("positions", "orders", "cycles", "risk_state", "snapshots", "rebalance_runs"):
                self.conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (self.user_id,))
            self.conn.execute(
                "UPDATE cash SET initial_capital = ?, cash_balance = ?, created_at = ?, updated_at = ? WHERE user_id = ?",
                (self.initial_capital, self.initial_capital, ts, ts, self.user_id),
            )
            self._insert_event("reset", {"initial_capital": self.initial_capital}, ts)
        self._risk = _empty_risk()
        self._risk_base = {}

    # ── 계정 ────────────────────────────────────────────────────────────
    @property
    def risk(self) -> dict:
        return self._risk

    @property
    def cash(self) -> float:
        row = self.conn.execute("SELECT cash_balance FROM cash WHERE user_id = ?", (self.user_id,)).fetchone()
        return float(row["cash_balance"])

    @property
    def initial(self) -> float:
        row = self.conn.execute("SELECT initial_capital FROM cash WHERE user_id = ?", (self.user_id,)).fetchone()
        return float(row["initial_capital"])

    @property
    def account(self) -> dict:
        """원본 state.json 의 계정 dict 와 같은 모양의 읽기 전용 사본(호환용)."""
        row = self.conn.execute("SELECT * FROM cash WHERE user_id = ?", (self.user_id,)).fetchone()
        return {
            "initial_capital": float(row["initial_capital"]),
            "cash_balance": float(row["cash_balance"]),
            "positions": self.positions(),
            "orders": self.orders(limit=None),
            "cycles": self.cycles(limit=None),
            "risk": self._risk,
            "created_at": row["created_at"],
        }

    def positions(self) -> dict[str, dict]:
        rows = self.conn.execute(
            "SELECT symbol, name, quantity, avg_price FROM positions WHERE user_id = ? AND quantity > 0 ORDER BY rowid",
            (self.user_id,),
        )
        return {
            r["symbol"]: {"name": r["name"], "quantity": int(r["quantity"]), "avg_price": float(r["avg_price"])}
            for r in rows
        }

    def position(self, symbol: str) -> dict | None:
        r = self.conn.execute(
            "SELECT name, quantity, avg_price FROM positions WHERE user_id = ? AND symbol = ?", (self.user_id, symbol)
        ).fetchone()
        if not r or int(r["quantity"]) <= 0:
            return None
        return {"name": r["name"], "quantity": int(r["quantity"]), "avg_price": float(r["avg_price"])}

    # ── 평가 ────────────────────────────────────────────────────────────
    def position_values(self, price_map: dict[str, float]) -> dict[str, float]:
        """종목별 평가액(현재가 없으면 평균단가로 평가)."""
        out: dict[str, float] = {}
        for symbol, p in self.positions().items():
            mark = float(price_map.get(symbol) or p.get("avg_price") or 0)
            out[symbol] = int(p["quantity"]) * mark
        return out

    def equity(self, price_map: dict[str, float]) -> tuple[float, float, dict[str, float]]:
        """(현금, 총자산, 종목별 평가액)."""
        values = self.position_values(price_map)
        cash = self.cash
        return cash, cash + sum(values.values()), values

    def account_summary(self, price_map: dict[str, float]) -> dict:
        cash, total, values = self.equity(price_map)
        initial = self.initial
        return {
            "initial_capital": initial,
            "cash_balance": round(cash, 2),
            "holdings_value": round(sum(values.values()), 2),
            "total_equity": round(total, 2),
            "pnl_pct": round((total / initial - 1) * 100, 2) if initial > 0 else None,
        }

    # ── 체결 ────────────────────────────────────────────────────────────
    def execute_trade(
        self,
        symbol: str,
        name: str,
        action: str,
        price: float,
        quantity: int,
        reason: str,
        *,
        cycle_id: str | None = None,
        origin: str = "auto",
    ) -> dict:
        """가상 장부 체결. 현금 부족·보유 없음이면 status=skipped 로 기록만 남긴다.

        판정 순서는 원본과 같다:
          매수 — 현금이 부족하면 가능한 수량까지만, 1주도 못 사면 생략
          매도 — 보유가 없으면 생략, 보유보다 많으면 보유 수량까지만
        현금·보유·주문 기록은 한 트랜잭션으로 쓴다.
        """
        cash = self.cash
        executed = int(quantity)
        existing = self.position(symbol)
        trade = {
            "time": now_iso(),
            "symbol": symbol,
            "name": name,
            "action": action,
            "quantity": executed,
            "price": float(price),
            "reason": reason,
        }

        if action == "buy":
            cost = price * executed
            if cash < cost:
                max_qty = int(cash // price) if price > 0 else 0
                if max_qty <= 0:
                    trade.update(
                        quantity=0,
                        status="skipped",
                        cash_balance=round(cash, 2),
                        reason=(
                            f"{reason} | 잔고 부족으로 미체결 "
                            f"(필요 {cost:,.0f}원 / 부족 {cost - cash:,.0f}원 / 가용현금 {cash:,.0f}원)"
                        ),
                    )
                    self._append_order(trade, cycle_id=cycle_id, origin=origin)
                    return trade
                executed = max_qty
        elif action == "sell":
            held = int(existing["quantity"]) if existing else 0
            if held <= 0:
                trade.update(
                    quantity=0, status="skipped", cash_balance=round(cash, 2), reason=f"{reason} | 보유 수량 없음"
                )
                self._append_order(trade, cycle_id=cycle_id, origin=origin)
                return trade
            executed = min(executed, held)
        else:
            raise ValueError(f"알 수 없는 주문 방향: {action}")

        ts = trade["time"]
        with self.conn:
            if action == "buy":
                if existing:
                    new_qty = int(existing["quantity"]) + executed
                    avg = (float(existing["avg_price"]) * int(existing["quantity"]) + price * executed) / new_qty
                    self.conn.execute(
                        "UPDATE positions SET quantity = ?, avg_price = ?, name = CASE WHEN name = '' THEN ? ELSE name END,"
                        " updated_at = ? WHERE user_id = ? AND symbol = ?",
                        (new_qty, avg, name, ts, self.user_id, symbol),
                    )
                else:
                    self.conn.execute(
                        "INSERT INTO positions (user_id, symbol, name, quantity, avg_price, updated_at)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (self.user_id, symbol, name, executed, float(price), ts),
                    )
                cash -= price * executed
            else:
                new_qty = max(0, int(existing["quantity"]) - executed)
                if new_qty == 0:
                    self.conn.execute("DELETE FROM positions WHERE user_id = ? AND symbol = ?", (self.user_id, symbol))
                else:
                    self.conn.execute(
                        "UPDATE positions SET quantity = ?, updated_at = ? WHERE user_id = ? AND symbol = ?",
                        (new_qty, ts, self.user_id, symbol),
                    )
                cash += price * executed
            self.conn.execute(
                "UPDATE cash SET cash_balance = ?, updated_at = ? WHERE user_id = ?", (cash, ts, self.user_id)
            )
            trade.update(quantity=executed, status="filled", cash_balance=round(cash, 2))
            self._insert_order(trade, cycle_id=cycle_id, origin=origin)
        return trade

    def _append_order(self, trade: dict, *, cycle_id: str | None = None, origin: str = "auto") -> None:
        with self.conn:
            self._insert_order(trade, cycle_id=cycle_id, origin=origin)

    def _insert_order(self, trade: dict, *, cycle_id: str | None, origin: str) -> None:
        known = {"time", "symbol", "name", "action", "quantity", "price", "reason", "status", "cash_balance"}
        extra = {k: v for k, v in trade.items() if k not in known}
        filled = trade.get("status") == "filled"
        qty = int(trade.get("quantity") or 0)
        self.conn.execute(
            "INSERT INTO orders (user_id, symbol, name, side, qty, limit_price, price, status, filled_qty,"
            " avg_fill_price, fill_source, origin, reason, cash_balance, cycle_id, extra, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, 'paper', ?, ?, ?, ?, ?, ?, ?)",
            (
                self.user_id,
                trade["symbol"],
                trade.get("name") or "",
                trade["action"],
                qty,
                float(trade["price"]),
                trade.get("status") or "",
                qty if filled else 0,
                float(trade["price"]) if filled else None,
                origin,
                str(trade.get("reason") or ""),
                trade.get("cash_balance"),
                cycle_id,
                _dumps(extra),
                trade["time"],
                trade["time"],
            ),
        )

    def orders(self, limit: int | None = 20) -> list[dict]:
        """최근 주문 기록(오래된 → 최근 순). 원본 orders 항목과 같은 키를 쓴다."""
        sql = "SELECT * FROM orders WHERE user_id = ? ORDER BY id DESC"
        params: tuple = (self.user_id,)
        if limit is not None:
            sql += " LIMIT ?"
            params += (int(limit),)
        rows = list(self.conn.execute(sql, params))[::-1]
        out = []
        for r in rows:
            item = {
                "time": r["created_at"],
                "symbol": r["symbol"],
                "name": r["name"],
                "action": r["side"],
                "quantity": int(r["qty"]),
                "price": float(r["price"]),
                "reason": r["reason"],
                "status": r["status"],
                "cash_balance": r["cash_balance"],
                "cycle_id": r["cycle_id"],
                "origin": r["origin"],
            }
            item.update(json.loads(r["extra"] or "{}"))
            out.append(item)
        return out

    # ── 사이클 로그 ─────────────────────────────────────────────────────
    def new_cycle_id(self, now: datetime | None = None) -> str:
        """PRD §4.9 형식 'YYYY-MM-DDTHH:MM:SS+09:00#n'. 같은 초에 여러 번이면 n 이 늘어난다."""
        stamp = (now or datetime.now(UTC)).astimezone(KST).isoformat(timespec="seconds")
        row = self.conn.execute(
            "SELECT COUNT(*) FROM cycles WHERE cycle_id LIKE ? ESCAPE '\\'", (stamp.replace("%", "\\%") + "#%",)
        ).fetchone()
        return f"{stamp}#{int(row[0]) + 1}"

    def append_cycle(self, cycle_log: dict) -> None:
        cycle_id = cycle_log.get("cycle_id") or self.new_cycle_id()
        cycle_log["cycle_id"] = cycle_id
        mode = (cycle_log.get("settings") or {}).get("mode") or cycle_log.get("mode")
        with self.conn:
            self.conn.execute(
                "INSERT INTO cycles (user_id, cycle_id, time, mode, dry_run, payload, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    self.user_id,
                    cycle_id,
                    str(cycle_log.get("time") or ""),
                    mode,
                    1 if cycle_log.get("dry_run") else 0,
                    _dumps(cycle_log),
                    now_iso(),
                ),
            )

    def cycles(self, limit: int | None = 50) -> list[dict]:
        sql = "SELECT payload FROM cycles WHERE user_id = ? ORDER BY id DESC"
        params: tuple = (self.user_id,)
        if limit is not None:
            sql += " LIMIT ?"
            params += (int(limit),)
        return [json.loads(r["payload"]) for r in self.conn.execute(sql, params)][::-1]

    def last_cycle(self) -> dict | None:
        rows = self.cycles(limit=1)
        return rows[-1] if rows else None

    # ── 스냅샷·감사 로그 ───────────────────────────────────────────────
    def record_snapshot(
        self, date: str, summary: dict, risk: dict | None = None, positions: dict | None = None
    ) -> None:
        """일별 현금·보유·평가액(같은 날은 마지막 값으로 덮어쓴다). positions 를 주면(live: 브로커 잔고) 그것을 쓴다."""
        risk = dict(risk or {})
        with self.conn:
            if "metrics" not in risk:  # 하루 1회 계산한 위험 지표(F-R4)를 뒤의 사이클 스냅샷이 지우지 않게
                old = self._snapshot_risk(date)
                if old and "metrics" in old:
                    risk["metrics"] = old["metrics"]
            self.conn.execute(
                "INSERT INTO snapshots (user_id, date, cash, holdings_value, total_equity, positions, risk, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (user_id, date) DO UPDATE SET cash = excluded.cash,"
                " holdings_value = excluded.holdings_value, total_equity = excluded.total_equity,"
                " positions = excluded.positions, risk = excluded.risk, created_at = excluded.created_at",
                (
                    self.user_id,
                    date,
                    float(summary["cash_balance"]),
                    float(summary["holdings_value"]),
                    float(summary["total_equity"]),
                    _dumps(self.positions() if positions is None else positions),
                    _dumps(risk),
                    now_iso(),
                ),
            )

    def _snapshot_risk(self, date: str) -> dict | None:
        r = self.conn.execute(
            "SELECT risk FROM snapshots WHERE user_id = ? AND date = ?", (self.user_id, date)
        ).fetchone()
        return json.loads(r["risk"]) if r else None

    def update_snapshot_risk(self, date: str, patch: dict) -> None:
        """그날 스냅샷 risk 에 키를 더한다(잔고·시각은 그대로)."""
        with self.conn:
            old = self._snapshot_risk(date)
            if old is None:
                raise ValueError(f"스냅샷 없음: {date}")
            self.conn.execute(
                "UPDATE snapshots SET risk = ? WHERE user_id = ? AND date = ?",
                (_dumps({**old, **patch}), self.user_id, date),
            )

    def snapshots(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM snapshots WHERE user_id = ? ORDER BY date", (self.user_id,))
        return [{**dict(r), "positions": json.loads(r["positions"]), "risk": json.loads(r["risk"])} for r in rows]

    def _insert_event(self, kind: str, detail: dict, ts: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO events (user_id, time, kind, detail) VALUES (?, ?, ?, ?)",
            (self.user_id, ts or now_iso(), kind, _dumps(detail)),
        )

    def log_event(self, kind: str, detail: dict | None = None) -> None:
        """감사 로그(비상정지·해제·초기화·마이그레이션 등)."""
        with self.conn:
            self._insert_event(kind, detail or {})

    def events(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT time, kind, detail FROM events WHERE user_id = ? ORDER BY id DESC LIMIT ?", (self.user_id, limit)
        )
        return [{"time": r["time"], "kind": r["kind"], "detail": json.loads(r["detail"])} for r in rows][::-1]


__all__ = ["Store", "StoreError", "now_iso"]
