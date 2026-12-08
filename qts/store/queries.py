"""챗봇·화면용 읽기 전용 조회 함수 (PRD §4.9 — 챗봇 도구가 이 함수를 그대로 쓴다).

모든 함수는 `db`(Store 또는 open_readonly() 결과 — `.conn`·`.user_id` 만 쓴다)를 받아 JSON 으로 바로 직렬화되는
dict/list 를 돌려준다. 쓰기는 하지 않는다(open_readonly 는 SQLite mode=ro 로 연다).

  account_status(db)                 계좌 요약(live = 마지막 사이클의 브로커 잔고, paper = 가상 장부)
  risk_status(db)                    비상정지·일손실·일 주문 수·미체결·LOST·최근 알림·위험 지표(VaR/CVaR·HHI·위험 기여도)
  recent_cycles(db, limit)           최근 사이클 로그(스키마 v1 키만, compact)
  find_cycles(db, symbol, date)      종목·날짜로 찾은 실제 사이클(dry-run 제외)
  orders(db, status, symbol, since)  주문 목록(상태 기계 대문자 상태로 통일)
  performance(db, start, end)        스냅샷 기반 수익률·MDD + 체결·슬리피지 요약
  rebalance_history(db, limit)       리밸런싱 코어 이력(before/target/after 비중 + 주문)
  strategy_info(db, strategy_id)     사용 중 전략 스펙·ML 모델 정보
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..broker import orders as O

V1_KEYS = (
    "schema_version",
    "cycle_id",
    "mode",
    "spec_id",
    "data",
    "candidates",
    "risk",
    "orders",
    "duration_ms",
    "errors",
)
_PAPER_STATUS = {"filled": O.FILLED, "skipped": "SKIPPED"}


@dataclass
class ReadOnlyDB:
    conn: sqlite3.Connection
    user_id: str

    def close(self) -> None:
        self.conn.close()


def open_readonly(db_path: Path, user_id: str = "local") -> ReadOnlyDB:
    conn = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return ReadOnlyDB(conn, user_id)


def _risk_state(db) -> dict:
    rows = db.conn.execute("SELECT key, value FROM risk_state WHERE user_id = ?", (db.user_id,))
    return {r["key"]: json.loads(r["value"]) for r in rows}


def _last_cycle(db, *, live_only: bool = False) -> dict | None:
    sql = "SELECT payload FROM cycles WHERE user_id = ? AND dry_run = 0"
    if live_only:
        sql += " AND mode IN ('mock', 'kis_paper', 'kis_live', 'live')"
    r = db.conn.execute(sql + " ORDER BY id DESC LIMIT 1", (db.user_id,)).fetchone()
    return json.loads(r["payload"]) if r else None


def _today_kst() -> str:
    from datetime import UTC, datetime

    return O.kst_date(datetime.now(UTC))


# ── 주문 ────────────────────────────────────────────────────────────────
def _order_row(r) -> dict:
    status = r["status"]
    return {
        "client_order_id": r["client_order_id"],
        "kis_order_no": r["kis_order_no"],
        "environment": r["environment"],
        "symbol": r["symbol"],
        "name": r["name"],
        "side": r["side"],
        "qty": int(r["qty"]),
        "limit_price": r["limit_price"],
        "status": _PAPER_STATUS.get(status, status),
        "filled_qty": int(r["filled_qty"] or 0),
        "avg_fill_price": r["avg_fill_price"],
        "slippage_pct": r["slippage_pct"],
        "fill_source": r["fill_source"],
        "origin": r["origin"],
        "message": r["message"] or "",
        "reason": r["reason"] or "",
        "cycle_id": r["cycle_id"],
        "created_at": r["created_at"],
        "updated_at": r["updated_at"],
    }


def orders(
    db, status: str | list[str] | None = None, symbol: str | None = None, since: str | None = None, limit: int = 50
):
    """최근 주문(최신 → 과거). status 는 대문자 상태(paper 가상 체결은 FILLED/SKIPPED 로 보인다). since = ISO 날짜·시각."""
    sql = "SELECT * FROM orders WHERE user_id = ?"
    params: list = [db.user_id]
    if symbol:
        sql += " AND symbol = ?"
        params.append(symbol)
    if since:
        sql += " AND created_at >= ?"
        params.append(since)
    sql += " ORDER BY id DESC"
    want = None if status is None else {status} if isinstance(status, str) else set(status)
    out = []
    for r in db.conn.execute(sql, params):
        row = _order_row(r)
        if want and row["status"] not in want:
            continue
        out.append(row)
        if len(out) >= limit:
            break
    return out


# ── 계좌 ────────────────────────────────────────────────────────────────
def _bot_quantities(db, environment: str | None) -> dict[str, int]:
    """봇(전략 auto + 코어 rebalance)이 그 환경에서 체결한 BUY − SELL 수량(F-O8). execution.OrderManager.bot_quantities 와 같은 규칙."""
    rows = db.conn.execute(
        "SELECT symbol, side, filled_qty FROM orders WHERE user_id = ? AND environment = ? AND origin IN ('auto', 'rebalance')"
        " AND client_order_id IS NOT NULL AND filled_qty > 0",
        (db.user_id, environment or ""),
    )
    out: dict[str, int] = {}
    for r in rows:
        q = int(r["filled_qty"])
        out[r["symbol"]] = out.get(r["symbol"], 0) + (q if r["side"] == "buy" else -q)
    return {k: v for k, v in out.items() if v}


def account_status(db) -> dict:
    """live: 마지막 사이클 잔고와 그 뒤 스냅샷(run-day 15:40·사이클 끝) 중 최신 + 봇 체결 기록. paper: 가상 장부."""
    from ..engine.execution import symbol_of

    row = db.conn.execute(
        "SELECT payload, created_at FROM cycles WHERE user_id = ? AND dry_run = 0 ORDER BY id DESC LIMIT 1",
        (db.user_id,),
    ).fetchone()
    last = json.loads(row["payload"]) if row else None
    snap = db.conn.execute(
        "SELECT * FROM snapshots WHERE user_id = ? ORDER BY date DESC, created_at DESC LIMIT 1", (db.user_id,)
    ).fetchone()
    acct = dict((last or {}).get("account") or {})
    live = acct.get("source") == "broker"
    asof = (last or {}).get("time")
    if live:
        env = acct.get("environment")
        bot = _bot_quantities(db, env)
        holdings = {}
        for sym, p in (acct.get("bot_positions") or {}).items():
            holdings[sym] = {"quantity": p.get("broker_qty", p.get("quantity")), "avg_price": p.get("avg_price"),
                             "current_price": p.get("current_price"), "name": p.get("name")}  # fmt: skip
        snap_risk = json.loads(snap["risk"] or "{}") if snap else {}
        if snap is not None and "reconcile" in snap_risk and (row is None or snap["created_at"] >= row["created_at"]):
            acct.update(
                cash_balance=snap["cash"], holdings_value=snap["holdings_value"], total_equity=snap["total_equity"]
            )
            init = acct.get("initial_capital")
            if init:
                acct["pnl_pct"] = round((float(snap["total_equity"]) / float(init) - 1) * 100, 2)
            holdings = {symbol_of(code): h for code, h in json.loads(snap["positions"] or "{}").items()}
            asof = snap["created_at"]
        positions = []
        for sym, h in holdings.items():
            bq = max(0, min(int(bot.get(sym, 0)), int(h.get("quantity") or 0)))
            positions.append(
                {
                    "symbol": sym,
                    "name": h.get("name") or sym,
                    "quantity": int(h.get("quantity") or 0),
                    "bot_qty": bq,
                    "avg_price": h.get("avg_price"),
                    "current_price": h.get("current_price"),
                    "bot_owned": bq > 0,
                }
            )
    else:
        rows = db.conn.execute(
            "SELECT symbol, name, quantity, avg_price FROM positions WHERE user_id = ? ORDER BY rowid", (db.user_id,)
        )
        positions = [{**dict(r), "current_price": None, "bot_owned": True} for r in rows]
    open_n = db.conn.execute(
        f"SELECT COUNT(*) FROM orders WHERE user_id = ? AND status IN ({','.join('?' * len(O.OPEN))})",
        (db.user_id, *O.OPEN),
    ).fetchone()[0]
    return {
        "asof": asof,
        "cycle_id": (last or {}).get("cycle_id"),
        "mode": (last or {}).get("mode") or ((last or {}).get("settings") or {}).get("mode"),
        "source": "broker" if live else "paper_ledger",
        "cash": acct.get("cash_balance"),
        "holdings_value": acct.get("holdings_value"),
        "total_equity": acct.get("total_equity"),
        "pnl_pct": acct.get("pnl_pct"),
        "positions": positions,
        "open_orders": int(open_n),
        "snapshot": (
            {"date": snap["date"], "total_equity": snap["total_equity"], "risk": json.loads(snap["risk"] or "{}")}
            if snap
            else None
        ),
    }


# ── 위험 ────────────────────────────────────────────────────────────────
def risk_status(db) -> dict:
    rs = _risk_state(db)
    last = _last_cycle(db) or {}
    risk = last.get("risk") or {}
    today = _today_kst()
    key = today.replace("-", "")
    lost_today = [o for o in orders(db, status=O.LOST, limit=200) if O.kst_date(o["created_at"]) == today]
    alerts = db.conn.execute(
        "SELECT time, detail FROM events WHERE user_id = ? AND kind = 'alert' ORDER BY id DESC LIMIT 10", (db.user_id,)
    )
    metrics = None
    for r in db.conn.execute("SELECT date, risk FROM snapshots WHERE user_id = ? ORDER BY date DESC", (db.user_id,)):
        m = json.loads(r["risk"] or "{}").get("metrics")
        if m:
            metrics = {"date": r["date"], **m}
            break
    var_keys = ("date", "asof", "confidence", "observations", "var_pct", "cvar_pct", "var_krw", "cvar_krw", "note", "missing")  # fmt: skip
    return {
        "kill_switch": bool(rs.get("kill_switch")),
        "halt_reason": rs.get("halt_reason") or "",
        "halted_at": rs.get("halted_at"),
        "auto_enabled": rs.get("auto_enabled", True) is not False,
        "date": today,
        "orders_today": int((rs.get("orders_count") or {}).get(key, 0)),
        "day_start_equity": (rs.get("day_start_equity") or {}).get(key),
        "daily_pnl_pct": risk.get("daily_pnl_pct"),
        "limits": risk.get("limits"),
        "last_cycle_skipped": risk.get("skipped") or [],
        "open_buy_exposure": risk.get("open_buy_exposure") or {},
        "open_orders": len(orders(db, status=list(O.OPEN), limit=500)),
        "lost_today": len(lost_today),
        "recent_alerts": [{"time": r["time"], **json.loads(r["detail"])} for r in alerts],
        # F-R4. 손실 % 는 양수 = 손실. date = 계산한 스냅샷 날짜(오늘이 아닐 수 있다)
        "var_cvar": {k: metrics.get(k) for k in var_keys} if metrics else None,
        "hhi": metrics.get("hhi") if metrics else None,
        "risk_contribution": metrics.get("risk_contribution") if metrics else None,
        "weights": metrics.get("weights") if metrics else None,
    }


# ── 사이클 ──────────────────────────────────────────────────────────────
def recent_cycles(db, limit: int = 5, compact: bool = True) -> list[dict]:
    rows = db.conn.execute(
        "SELECT payload FROM cycles WHERE user_id = ? ORDER BY id DESC LIMIT ?", (db.user_id, int(limit))
    )
    out = []
    for r in rows:
        p = json.loads(r["payload"])
        out.append({k: p.get(k) for k in V1_KEYS} | {"time": p.get("time"), "note": p.get("note")} if compact else p)
    return out


def find_cycles(db, symbol: str | None = None, date: str | None = None, limit: int = 20) -> list[dict]:
    """실제(dry-run 아님) 사이클을 최신 → 과거로. symbol = 그 종목을 판단한 사이클만, date = KST 날짜(YYYY-MM-DD).

    사이클 로그 스키마가 생기기 전 기록(candidates 없음)은 symbol 로는 찾을 수 없다.
    """
    sql = "SELECT payload FROM cycles WHERE user_id = ? AND dry_run = 0"
    params: list = [db.user_id]
    if date:
        sql += " AND substr(cycle_id, 1, 10) = ?"
        params.append(date)
    out = []
    for r in db.conn.execute(sql + " ORDER BY id DESC", params):
        p = json.loads(r["payload"])
        cands = p.get("candidates") or []
        if symbol:
            cands = [c for c in cands if c.get("symbol") == symbol]
            if not cands:
                continue
        out.append({k: p.get(k) for k in V1_KEYS} | {"time": p.get("time"), "note": p.get("note"), "candidates": cands})
        if len(out) >= int(limit):
            break
    return out


# ── 성과 ────────────────────────────────────────────────────────────────
def performance(db, start: str | None = None, end: str | None = None) -> dict:
    sql = "SELECT date, total_equity, cash, holdings_value FROM snapshots WHERE user_id = ?"
    params: list = [db.user_id]
    if start:
        sql += " AND date >= ?"
        params.append(start)
    if end:
        sql += " AND date <= ?"
        params.append(end)
    snaps = [dict(r) for r in db.conn.execute(sql + " ORDER BY date", params)]
    equity = [float(s["total_equity"]) for s in snaps]
    peak, mdd = 0.0, 0.0
    for e in equity:
        peak = max(peak, e)
        if peak > 0:
            mdd = min(mdd, e / peak - 1)
    daily = [
        {"date": snaps[i]["date"], "return_pct": round((equity[i] / equity[i - 1] - 1) * 100, 4)}
        for i in range(1, len(equity))
        if equity[i - 1] > 0
    ]
    fills = [
        o
        for o in orders(db, status=O.FILLED, limit=10_000)
        if (o["environment"] != "paper" or o["fill_source"])
        and (not start or O.kst_date(o["created_at"]) >= start)
        and (not end or O.kst_date(o["created_at"]) <= end)
    ]
    slips = [o["slippage_pct"] for o in fills if o["slippage_pct"] is not None]
    return {
        "start": snaps[0]["date"] if snaps else None,
        "end": snaps[-1]["date"] if snaps else None,
        "days": len(snaps),
        "start_equity": equity[0] if equity else None,
        "end_equity": equity[-1] if equity else None,
        "return_pct": round((equity[-1] / equity[0] - 1) * 100, 4) if len(equity) >= 2 and equity[0] > 0 else None,
        "max_drawdown_pct": round(mdd * 100, 4),
        "daily": daily,
        "fills": len(fills),
        "avg_slippage_pct": round(sum(slips) / len(slips), 4) if slips else None,
    }


# ── 리밸런싱 코어 (M7-A) ───────────────────────────────────────────────
def rebalance_history(db, limit: int = 20) -> list[dict]:
    """최근 리밸런스(최신 → 과거). before/target/after = {종목: 코어 몫 안 비중 %, "CASH": %}.

    after 는 주문이 모두 끝나 체결 수량이 확정된 뒤에만 있고, 그전이나 제안 단계에서는 None 이다.
    """
    if not db.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'rebalance_runs'").fetchone():
        return []  # M7 이전 DB 를 읽기 전용으로 연 경우
    rows = db.conn.execute(
        "SELECT * FROM rebalance_runs WHERE user_id = ? ORDER BY id DESC LIMIT ?", (db.user_id, int(limit))
    ).fetchall()
    out = []
    for r in rows:
        placed = db.conn.execute(
            "SELECT * FROM orders WHERE user_id = ? AND cycle_id = ? ORDER BY id", (db.user_id, f"rebalance#{r['id']}")
        )
        out.append(
            {
                k: r[k]
                for k in (
                    "id",
                    "environment",
                    "trigger",
                    "status",
                    "method",
                    "capital",
                    "nav",
                    "max_drift_pct",
                    "note",
                    "created_at",
                    "approved_at",
                    "finished_at",
                )
            }  # fmt: skip
            | {k: json.loads(r[k]) if r[k] else None for k in ("before", "target", "after")}
            | {"proposed_orders": json.loads(r["plan"]), "orders": [_order_row(o) for o in placed]}
        )
    return out


# ── 전략 ────────────────────────────────────────────────────────────────
def strategy_info(db, strategy_id: str | None = None) -> dict:
    last = _last_cycle(db) or {}
    slog = ((last.get("settings") or {}).get("strategy")) or {}
    sid = strategy_id or slog.get("id") or None
    info: dict = {
        "strategy_id": sid,
        "spec_id": last.get("spec_id"),
        "signal_mode": last.get("signal_mode"),
        "applied": slog.get("applied"),
        "version": slog.get("version"),
        "checksum": slog.get("checksum"),
        "ml": slog.get("ml"),
        "error": slog.get("error"),
        "spec": None,
    }
    if sid:
        try:
            from ..strategy.spec import latest_approved

            spec = latest_approved(sid)
        except Exception as exc:  # noqa: BLE001
            info["spec_error"] = str(exc)
            spec = None
        if spec is not None:
            info["spec"] = {
                "id": spec.id,
                "version": spec.version,
                "entry": spec.entry,
                "exit": spec.exit,
                "universe": list(spec.universe),
                "max_symbols": spec.position_sizing.max_symbols,
                "stop_loss_pct": spec.stops.stop_loss_pct,
                "ml": {"enabled": spec.ml.enabled, "use": spec.ml.use, "model_id": spec.ml.model_id},
            }
    return info


__all__ = [
    "ReadOnlyDB",
    "account_status",
    "find_cycles",
    "open_readonly",
    "orders",
    "performance",
    "rebalance_history",
    "recent_cycles",
    "risk_status",
    "strategy_info",
]
