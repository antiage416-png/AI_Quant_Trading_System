"""일일 리포트 (PRD §5 관측) — `qts report --date`, run-day 15:40.

자료는 전부 SQLite(스냅샷·주문·사이클 로그·이벤트)에서 읽는다. 위험 지표만 그날 스냅샷의 보유 + 일봉으로 계산해
스냅샷 risk.metrics 에 저장한다(하루 1회, 다시 돌리면 덮어씀).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import UTC, date, datetime, time
from pathlib import Path

import pandas as pd

from ..broker import orders as O
from ..calendar import KST
from ..data.panel import panel_from_candles
from ..data.universe import STOCK_MAP
from ..risk.metrics import portfolio_risk
from ..store import queries

logger = logging.getLogger(__name__)
CLOSE_READY = time(15, 40)


def _name(symbol: str) -> str:
    return (STOCK_MAP.get(symbol) or {}).get("name", symbol)


# ── 위험 지표 ────────────────────────────────────────────────────────────
def update_snapshot_risk(store, market, day: str, settings, *, now: datetime | None = None) -> dict | None:
    """그날 스냅샷의 실제 보유로 위험 지표를 계산해 저장. 스냅샷이 없으면 None."""
    from ..engine.execution import symbol_of

    snap = next((s for s in store.snapshots() if s["date"] == day), None)
    if snap is None:
        return None
    now = (now or datetime.now(UTC)).astimezone(KST)
    last_day = date.fromisoformat(day)
    values: dict[str, float] = {}
    candles: dict[str, list[dict]] = {}
    unpriced = []
    for key, p in snap["positions"].items():
        qty = int(p.get("quantity") or 0)
        if qty <= 0:
            continue
        symbol = symbol_of(key)
        rows = []
        try:
            for r in market.daily_candles(symbol).get("candles") or []:
                d = datetime.fromtimestamp(int(r["time"]), KST).date()
                partial = d == now.date() and now.time() < CLOSE_READY  # 장중 미완성 봉은 쓰지 않는다
                if d <= last_day and not partial and r.get("close"):
                    rows.append(r)
        except Exception as exc:  # noqa: BLE001 - 한 종목 시세 실패로 리포트를 멈추지 않는다
            logger.warning("위험 지표 시세 실패 %s: %s", symbol, exc)
        price = float(rows[-1]["close"]) if rows else float(p.get("current_price") or p.get("avg_price") or 0)
        if price <= 0:
            unpriced.append(symbol)
            continue
        values[symbol] = qty * price
        if rows:
            candles[symbol] = rows
    closes = panel_from_candles(candles).close if candles else pd.DataFrame()
    m = portfolio_risk(
        values,
        float(snap["total_equity"]),
        closes,
        confidence=settings.risk_var_confidence,
        lookback=settings.risk_var_lookback,
    )
    m["missing"] += unpriced
    m["asof"] = closes.index[-1].date().isoformat() if len(closes) else None
    m["computed_at"] = now.isoformat(timespec="seconds")
    store.update_snapshot_risk(day, {"metrics": m})
    return m


# ── 자료 모으기 ──────────────────────────────────────────────────────────
def build_report(store, day: str) -> dict:
    date.fromisoformat(day)  # 형식 검사
    snaps = store.snapshots()
    snap = next((s for s in snaps if s["date"] == day), None)
    prev = next((s for s in reversed(snaps) if s["date"] < day), None)
    rows = store.conn.execute(
        "SELECT payload FROM cycles WHERE user_id = ? AND dry_run = 0 AND cycle_id LIKE ? ORDER BY id",
        (store.user_id, f"{day}T%"),
    )
    cycles = [json.loads(r["payload"]) for r in rows]
    orders = [o for o in queries.orders(store, limit=100_000) if O.kst_date(o["created_at"]) == day]
    orders.reverse()
    fills = [o for o in orders if o["filled_qty"] > 0]
    slips = [o["slippage_pct"] for o in fills if o["slippage_pct"] is not None]
    events = store.conn.execute(
        "SELECT time, detail FROM events WHERE user_id = ? AND kind = 'alert'", (store.user_id,)
    )
    alerts = [
        {"time": r["time"], **json.loads(r["detail"])} for r in events if O.kst_date(r["time"]) == day
    ]  # fmt: skip
    skipped = [x for c in cycles for x in (c.get("risk") or {}).get("skipped") or []]
    ml = []
    for c in cycles[-1:]:  # 하루의 마지막 사이클
        for cand in c.get("candidates") or []:
            info = cand.get("ml") or {}
            if info.get("shap_top"):
                ml.append(
                    {"symbol": cand["symbol"], "name": cand.get("name"), "decision": cand["decision"],
                     **{k: info.get(k) for k in ("score", "rank", "of", "model_id", "shap_method", "shap_top")}}
                )  # fmt: skip
    ml.sort(key=lambda x: (x["decision"] not in ("BUY", "SELL"), x["rank"] or 10**6))
    equity = float(snap["total_equity"]) if snap else None
    change = equity - float(prev["total_equity"]) if snap and prev else None
    return {
        "date": day,
        "mode": cycles[-1].get("mode") if cycles else None,
        "spec_id": cycles[-1].get("spec_id") if cycles else None,
        "equity": equity,
        "cash": float(snap["cash"]) if snap else None,
        "holdings_value": float(snap["holdings_value"]) if snap else None,
        "prev_date": prev["date"] if prev else None,
        "day_change": change,
        "day_change_pct": change / float(prev["total_equity"]) * 100
        if change is not None and prev["total_equity"]
        else None,
        "total_pnl_pct": (equity / store.initial - 1) * 100 if equity is not None and store.initial > 0 else None,
        "cycles": len(cycles),
        "errors": [e for c in cycles for e in c.get("errors") or []],
        "orders": orders,
        "status_counts": dict(Counter(o["status"] for o in orders)),
        "fills": len(fills),
        "avg_slippage_pct": sum(slips) / len(slips) if slips else None,
        "worst_slippage_pct": max(slips) if slips else None,
        "skipped": skipped,
        "skipped_counts": dict(Counter(x["reason"] for x in skipped)),
        "risk": (snap["risk"].get("metrics") if snap else None),
        "reconcile": (snap["risk"].get("reconcile") if snap else None),
        "ml": ml,
        "alerts": alerts,
    }


# ── 글 ──────────────────────────────────────────────────────────────────
def _won(x) -> str:
    return "-" if x is None else f"{x:,.0f}원"


def _pc(x, sign: bool = True, digits: int = 2) -> str:
    return "-" if x is None else f"{x:+.{digits}f}%" if sign else f"{x:.{digits}f}%"


def _cell(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def render(r: dict) -> str:
    lines = [f"# 일일 리포트 {r['date']} ({r['mode'] or '사이클 없음'})", "", "## 자산·손익", ""]
    if r["equity"] is None:
        lines.append("이 날짜의 계좌 스냅샷이 없습니다.")
    else:
        lines += [
            f"- 총자산 **{_won(r['equity'])}** (현금 {_won(r['cash'])}, 보유 {_won(r['holdings_value'])})",
            f"- 직전 스냅샷({r['prev_date'] or '없음'}) 대비 {_won(r['day_change'])} ({_pc(r['day_change_pct'])})"
            f" / 초기 자본 대비 {_pc(r['total_pnl_pct'])}",
        ]
    if r["reconcile"] is not None:
        lines.append(f"- 장부↔잔고 불일치 {r['reconcile'].get('mismatch_count', 0)}건")
    lines += [f"- 사이클 {r['cycles']}회, 전략 {r['spec_id'] or '-'}", *[f"- 오류: {e}" for e in r["errors"]]]

    counts = ", ".join(f"{k} {v}" for k, v in sorted(r["status_counts"].items())) or "없음"
    lines += ["", "## 주문·체결", "", f"- 주문 {len(r['orders'])}건 ({counts}), 체결 {r['fills']}건"]
    lines.append(
        f"- 슬리피지(+ = 불리) 평균 {_pc(r['avg_slippage_pct'], digits=3)}, 가장 나쁨 {_pc(r['worst_slippage_pct'], digits=3)}"
    )
    if r["orders"]:
        lines += ["", "| 종목 | 방향 | 체결/주문 | 평균가 | 상태 | 슬리피지 |", "|---|---|---:|---:|---|---:|"]
        for o in r["orders"]:
            price = o["avg_fill_price"]
            lines.append(
                f"| {_cell(o['name'])} {o['symbol']} | {o['side']} | {o['filled_qty']}/{o['qty']} | "
                f"{'-' if price is None else format(price, ',.0f')} | {o['status']} | {_pc(o['slippage_pct'], digits=3)} |"
            )
    lines += ["", "## 생략한 주문", ""]
    if r["skipped"]:
        lines.append("- " + ", ".join(f"{k} {v}건" for k, v in sorted(r["skipped_counts"].items())))
        lines += [f"- {x['symbol']} {x.get('side', '')}: {x['detail']}" for x in r["skipped"]]
    else:
        lines.append("없음")

    lines += ["", "## 위험 지표", ""]
    m = r["risk"]
    if m is None:
        lines.append("계산하지 않음")
    else:
        pct = round(m["confidence"] * 100)
        lines += [
            f"- 1일 VaR {pct}%: 총자산의 {_pc(m['var_pct'], False)} ({_won(m['var_krw'])}) / CVaR "
            f"{_pc(m['cvar_pct'], False)} ({_won(m['cvar_krw'])}), 최근 {m['observations']}일, 기준일 {m.get('asof') or '-'}",
            f"- HHI {'-' if m['hhi'] is None else format(m['hhi'], '.3f')}"
            f" (실질 종목 수 {'-' if m['effective_n'] is None else format(m['effective_n'], '.1f')}),"
            f" 투자 비중 {_pc(m['invested_pct'], False, 1)}",
        ]
        if m["note"]:
            lines.append(f"- 참고: {m['note']}")
        if m["missing"]:
            lines.append(f"- 시세가 부족해 빠진 종목: {', '.join(m['missing'])}")
        if m["risk_contribution"]:
            lines += ["", "| 종목 | 비중 | 위험 기여 |", "|---|---:|---:|"]
            for s, rc in sorted(m["risk_contribution"].items(), key=lambda kv: -kv[1]):
                lines.append(f"| {_cell(_name(s))} {s} | {m['weights'][s] * 100:.1f}% | {rc * 100:.1f}% |")

    lines += ["", "## ML 상위 근거", ""]
    if not r["ml"]:
        lines.append("ML 점수가 기록된 종목 없음(채택된 모델이 없거나 스펙이 ML 을 쓰지 않음)")
    for x in r["ml"][:5]:
        rank = "-" if x["rank"] is None else f"{x['rank']}/{x['of']}"
        lines.append(f"- **{x['name']} {x['symbol']}** {x['decision']}, ML 순위 {rank} ({x['model_id']})")
        lines += [f"  - {row[4]} ({row[1]:+.5f})" for row in x["shap_top"]]
    if r["alerts"]:
        lines += ["", "## 알림", "", *[f"- [{a.get('kind')}] {a.get('message')}" for a in r["alerts"]]]
    return "\n".join(lines) + "\n"


def summary_text(r: dict) -> str:
    """알림용 짧은 요약."""
    m = r["risk"] or {}
    parts = [
        f"{r['date']} 총자산 {_won(r['equity'])} ({_pc(r['day_change_pct'])})",
        f"주문 {len(r['orders'])} / 체결 {r['fills']} / 생략 {len(r['skipped'])}",
        f"VaR95 {_pc(m.get('var_pct'), False)}",
    ]
    if r["status_counts"].get(O.LOST):
        parts.append(f"LOST {r['status_counts'][O.LOST]}건 확인 필요")
    return " · ".join(parts)


def write_report(store, day: str, out_dir: Path) -> tuple[Path, dict]:
    r = build_report(store, day)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{day}.md"
    path.write_text(render(r), encoding="utf-8")
    return path, r


__all__ = ["build_report", "render", "summary_text", "update_snapshot_risk", "write_report"]
