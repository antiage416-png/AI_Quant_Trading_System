"""투자 비서 도구 10개. 각 함수 = qts.store.queries 호출 + 직렬화 + 요약 한 문장."""

from __future__ import annotations

from datetime import datetime, timedelta

from qts.broker import orders as O
from qts.data.universe import STOCK_MAP
from qts.ml import registry as ml_registry
from qts.store import queries as Q
from qts.strategy import spec as specs

from ...engine.context import ServerContext
from ...engine.tools import ToolInputError
from . import patterns
from .data import CLOSE, KST, TradingData, kst_day, kst_iso, name_of, neutral, num, out, parse_date, resolve_symbol

SHAP_NOTE = "모델 판단 요인일 뿐이며, 주가가 오르거나 내릴 이유가 아닙니다."
ORDER_STATUS = {
    "PENDING": "전송 전",
    "ACCEPTED": "접수됨, 미체결",
    "PARTIALLY_FILLED": "일부 체결",
    "FILLED": "모두 체결",
    "REJECTED": "거부됨",
    "CANCEL_REQUESTED": "취소 요청 중",
    "CANCELLED": "취소됨",
    "UNKNOWN": "전송 결과를 모름 — 확인 필요",
    "LOST": "증권사 기록에서 찾지 못함 — 직접 확인 필요",
    "SKIPPED": "주문하지 않음",
}
DECISION = {"BUY": "매수 판단", "SELL": "매도 판단", "HOLD": "보유 유지", "NONE": "관망", "ERROR": "판단 불가"}
LIMIT_LABEL = {
    "budget_qty": "1회 예산",
    "atr_rule": "ATR 위험 룰",
    "weight_cap": "종목 비중 상한",
    "cash_cap": "주문가능 현금",
}


def _warn(data: dict, warning: str | None) -> str:
    if warning:
        data["stale_warning"] = warning
    return f" 주의: {warning}" if warning else ""


def _skips(rows) -> list[dict]:
    return [
        {
            "symbol": s.get("symbol"),
            "name": name_of(s.get("symbol")),
            "side": s.get("side"),
            "code": s.get("reason"),
            "detail": s.get("detail"),
        }
        for s in rows or []
    ]


# ── 계좌 ────────────────────────────────────────────────────────────────
def _holdings(acc: dict) -> list[dict]:
    rows, equity = [], acc.get("total_equity")
    for p in acc["positions"]:
        qty, avg, cur = p.get("quantity") or 0, p.get("avg_price"), p.get("current_price")
        value = cur * qty if cur else None
        rows.append(
            {
                "symbol": p["symbol"],
                "name": p.get("name") or name_of(p["symbol"]),
                "sector": STOCK_MAP.get(p["symbol"], {}).get("sector"),
                "qty": qty,
                "avg_price": num(avg),
                "current_price": num(cur),
                "value": num(value),
                "pnl_pct": num((cur / avg - 1) * 100) if cur and avg else None,
                "weight_pct": num(value / equity * 100) if value and equity else None,
                "bot_owned": bool(p.get("bot_owned")),
            }
        )
    return rows


def get_account_status(td: TradingData, ctx: ServerContext) -> dict:
    with td.open(ctx.user_id) as db:
        acc, risk = Q.account_status(db), Q.risk_status(db)
    rows = _holdings(acc)
    data = {
        "mode": acc["mode"],
        "cash": num(acc["cash"]),
        "holdings_value": num(acc["holdings_value"]),
        "equity": num(acc["total_equity"]),
        "pnl_pct": num(acc["pnl_pct"]),
        "holdings_count": len(rows),
        "holdings": rows,
        "open_orders": acc["open_orders"],
        "halt": {"on": risk["kill_switch"], "reason": risk["halt_reason"], "since": kst_iso(risk["halted_at"])},
        "cycle_id": acc["cycle_id"],
    }
    if rows and all(r["current_price"] is None for r in rows):
        data["note"] = "현재가 기록이 없어 종목별 평가액과 손익률은 알 수 없습니다."
    warn = _warn(data, td.stale_warning(acc["asof"]))
    halt = f" 비상정지 중({risk['halt_reason']})." if risk["kill_switch"] else ""
    if acc["total_equity"] is None:
        summary = "계좌 기록이 없습니다."
    else:
        summary = (
            f"총자산 {num(acc['total_equity'], 0):,}원, 현금 {num(acc['cash'], 0):,}원, 보유 {len(rows)}종목입니다."
        )
    return out("get_account_status", data, summary + halt + warn, acc["asof"], cycle_id=acc["cycle_id"])


# ── 위험 ────────────────────────────────────────────────────────────────
def get_risk_status(td: TradingData, ctx: ServerContext) -> dict:
    with td.open(ctx.user_id) as db:
        r, acc = Q.risk_status(db), Q.account_status(db)
    holdings = _holdings(acc)
    sectors: dict[str, float] = {}
    for h in holdings:
        if h["weight_pct"] is not None:
            key = h["sector"] or "기타"
            sectors[key] = sectors.get(key, 0) + h["weight_pct"]
    limits = r["limits"] or {}
    loss_limit, pnl = limits.get("daily_loss_limit_pct"), r["daily_pnl_pct"]
    var = r["var_cvar"] or {}
    data = {
        "halt": {"on": r["kill_switch"], "reason": r["halt_reason"], "since": kst_iso(r["halted_at"])},
        "daily_pnl_pct": num(pnl),
        "daily_loss_limit_pct": num(loss_limit),
        "loss_room_pct": num(loss_limit + pnl) if loss_limit is not None and pnl is not None else None,
        "orders_today": r["orders_today"],
        "max_orders_per_day": limits.get("max_orders_per_day"),
        "stock_weights": [{"name": h["name"], "weight_pct": h["weight_pct"]} for h in holdings],
        "stock_cap_pct": num(limits.get("max_position_pct")),
        "sector_weights": [{"sector": k, "weight_pct": num(v)} for k, v in sorted(sectors.items(), key=lambda x: -x[1])],
        "sector_cap_pct": num(td.sector_cap_pct),
        "open_buy_amount": num(sum(r["open_buy_exposure"].values())),
        "open_orders": r["open_orders"],
        "lost_today": r["lost_today"],
        "var": {
            "confidence_pct": num((var.get("confidence") or 0) * 100) or None,
            "var_pct": num(var.get("var_pct")),
            "cvar_pct": num(var.get("cvar_pct")),
            "date": var.get("date"),
            "note": "하루 최대 예상 손실(양수 = 손실)" if var.get("var_pct") is not None else "기록 없음",
        },
        "hhi": num(r["hhi"], 4),
        "last_cycle_skipped": _skips(r["last_cycle_skipped"])[:10],
        "recent_alerts": [{"time": kst_iso(a.get("time")), "message": a.get("message") or a.get("title")} for a in r["recent_alerts"][:5]],
    }  # fmt: skip
    warn = _warn(data, td.stale_warning(acc["asof"]))
    bits = []
    if pnl is not None and loss_limit is not None:
        bits.append(f"당일 손익 {num(pnl)}%(일손실 한도 -{num(loss_limit)}%)")
    if sectors:
        top = max(sectors, key=sectors.get)
        cap = f", 상한 {num(td.sector_cap_pct)}%" if td.sector_cap_pct else ""
        bits.append(f"가장 큰 섹터는 {top} {num(sectors[top])}%{cap}")
    state = f"비상정지 중입니다({r['halt_reason']})." if r["kill_switch"] else "비상정지는 꺼져 있습니다."
    return out("get_risk_status", data, " ".join([state, *(f"{b}." for b in bits)]) + warn, acc["asof"], cycle_id=acc["cycle_id"])  # fmt: skip


# ── 사이클 ──────────────────────────────────────────────────────────────
def _candidate(c: dict) -> dict:
    ml = c.get("ml") or {}
    rule = c.get("rule") or {}
    return {
        "symbol": c.get("symbol"),
        "name": c.get("name") or name_of(c.get("symbol")),
        "decision": c.get("decision"),
        "decision_text": DECISION.get(c.get("decision"), ""),
        "qty": c.get("qty"),
        "rule_score": num(rule.get("score"), 4),
        "variables": (rule.get("expr_values") or {}).get("variables"),
        "ml_score": num(ml.get("score"), 4),
        "ml_rank": ml.get("rank"),
        "reasons": [neutral(x) for x in (c.get("reasons") or [])][-3:],
    }


def get_recent_cycles(td: TradingData, ctx: ServerContext, n: int = 5, symbol: str | None = None) -> dict:
    sym = resolve_symbol(symbol) if symbol else None
    with td.open(ctx.user_id) as db:
        cycles = Q.find_cycles(db, sym, limit=n)
    rows = []
    for c in cycles:
        cands = c["candidates"] or []
        shown = cands if sym else [x for x in cands if x.get("decision") in ("BUY", "SELL", "ERROR") or x.get("qty")]
        risk = c.get("risk") or {}
        skips = _skips(risk.get("skipped"))
        rows.append(
            {
                "cycle_id": c["cycle_id"],
                "mode": c["mode"],
                "spec_id": c["spec_id"],
                "judged": len(cands),
                "ordered": sum(1 for x in cands if x.get("qty")),
                "candidates": [_candidate(x) for x in shown][:6],
                "skipped": [s for s in skips if not sym or s["symbol"] == sym][:6],
                "halt": risk.get("halt"),
                "errors": (c.get("errors") or [])[:2],
                **({} if c.get("schema_version") else {"note": "옛 형식 기록이라 판단 내용이 없습니다."}),
            }
        )
    asof = rows[0]["cycle_id"].split("#")[0] if rows else ""
    data = {"count": len(rows), "cycles": rows}
    warn = _warn(data, td.stale_warning(asof)) if rows else ""
    who = f"{name_of(sym)}를 판단한 " if sym else ""
    summary = (
        f"{who}최근 사이클 {len(rows)}건입니다(최신 {rows[0]['cycle_id']})."
        if rows
        else f"{who}사이클 기록이 없습니다."
    )
    return out("get_recent_cycles", data, summary + warn, asof, cycle_id=rows[0]["cycle_id"] if rows else None)


def explain_signal(td: TradingData, ctx: ServerContext, symbol: str, date: str | None = None) -> dict:
    sym, name = resolve_symbol(symbol), name_of(resolve_symbol(symbol))
    if date:
        parse_date(date)
    with td.open(ctx.user_id) as db:
        cycles = Q.find_cycles(db, sym, date)
        history = cycles if not date else Q.find_cycles(db, sym)
        order_rows = [o for o in Q.orders(db, symbol=sym, limit=50) if not date or O.kst_date(o["created_at"]) == date]
    trade = next((c for c in history if c["candidates"][0].get("qty")), None)
    last_trade = trade and {
        "cycle_id": trade["cycle_id"],
        "decision": trade["candidates"][0]["decision"],
        "qty": trade["candidates"][0]["qty"],
    }
    # 그날 사이클이 여럿이면 주문이 나간 것을 먼저 본다
    pick = next((c for c in cycles if date and c["candidates"][0].get("qty")), cycles[0] if cycles else None)
    orders = [
        {
            "cycle_id": o["cycle_id"],
            "side": o["side"],
            "qty": o["qty"],
            "status": o["status"],
            "reason": neutral(o["reason"] or o["message"]),
        }
        for o in order_rows[:3]
    ]
    when = f"{date}에 " if date else ""
    if pick is None:
        data = {"found": False, "symbol": sym, "name": name, "cycle_id": orders[0]["cycle_id"] if orders else None}
        data |= {"orders": orders, "last_trade": last_trade}
        if orders:
            summary = f"{when}{name}를 판단한 상세 기록은 없고, 주문 기록 {len(orders)}건의 사유만 남아 있습니다."
        else:
            summary = f"{when}{name}를 판단한 기록이 없습니다."
        return out("explain_signal", data, summary, (orders and kst_day(order_rows[0]["created_at"])) or "", cycle_id=data["cycle_id"])  # fmt: skip
    c = pick["candidates"][0]
    rule, ml, sizing = c.get("rule") or {}, c.get("ml") or {}, c.get("sizing") or {}
    ev = rule.get("expr_values") or {}
    skips = [s for s in _skips((pick.get("risk") or {}).get("skipped")) if s["symbol"] == sym]
    data = {
        "found": True,
        "symbol": sym,
        "name": name,
        "cycle_id": pick["cycle_id"],
        "price_date": (pick.get("data") or {}).get("asof"),
        "spec_id": pick.get("spec_id"),
        "decision": c.get("decision"),
        "decision_text": DECISION.get(c.get("decision"), ""),
        "qty": c.get("qty"),
        "price": num(c.get("price")),
        "rule": {
            "entry_expr": ev.get("entry_expr"),
            "entry_met": rule.get("entry"),
            "exit_expr": ev.get("exit_expr"),
            "exit_met": rule.get("exit"),
            "params": ev.get("params"),
            "variables": ev.get("variables"),
            "score": num(rule.get("score"), 4),
        },
        "ml": {
            "score": num(ml.get("score"), 4),
            "rank": ml.get("rank"),
            "of": ml.get("of"),
            "model_id": ml.get("model_id"),
        }
        if ml
        else None,
        "model_explanation": _shap(ml),
        "sizing": {
            "limits": [{"limit": LIMIT_LABEL[k], "qty": sizing[k]} for k in LIMIT_LABEL if sizing.get(k) is not None],
            "binding": LIMIT_LABEL.get(sizing.get("binding")),
            "final_qty": sizing.get("final"),
        }
        if sizing
        else None,
        "skipped": skips,
        "reasons": [neutral(x) for x in c.get("reasons") or []][:6],
        "orders": [o for o in orders if o["cycle_id"] == pick["cycle_id"]],
        "last_trade": last_trade,
    }
    if not ev.get("entry_expr"):
        data["rule"]["note"] = "이 사이클에는 산식과 변수값이 기록되지 않았습니다."
    warn = _warn(data, td.stale_warning(pick["cycle_id"].split("#")[0])) if not date else ""
    head = f"{pick['cycle_id']} 사이클에서 {name}는 {DECISION.get(c.get('decision'), c.get('decision'))}"
    if c.get("qty"):
        tail = f", {c['qty']}주 주문했습니다."
    elif skips:
        tail = f"이었지만 주문하지 않았습니다: {skips[0]['detail']}"
    else:
        tail = "이며 주문하지 않았습니다."
    return out("explain_signal", data, head + tail + warn, pick["cycle_id"].split("#")[0], cycle_id=pick["cycle_id"])


def _shap(ml: dict) -> dict | str:
    top = ml.get("shap_top") or []
    if not top:
        return "모델 설명 없음"
    rows = [{"feature": t[2], "contribution": num(t[1], 6), "value": num(t[3], 4), "text": t[4]} for t in top[:5]]
    return {"method": ml.get("shap_method"), "top": rows, "note": SHAP_NOTE}


# ── 주문 ────────────────────────────────────────────────────────────────
def get_orders(
    td: TradingData, ctx: ServerContext, status: str | None = None, since: str | None = None, symbol: str | None = None, n: int = 10
) -> dict:  # fmt: skip
    sym = resolve_symbol(symbol) if symbol else None
    want = {"open": list(O.OPEN), "problem": ["UNKNOWN", "LOST", "REJECTED"]}.get(status or "", status)
    start = td.since(since, 30)
    with td.open(ctx.user_id) as db:
        rows = [o for o in Q.orders(db, want, sym, limit=500) if O.kst_date(o["created_at"]) >= start]
        acc = Q.account_status(db)
    shown = [
        {
            "client_order_id": o["client_order_id"],
            "date": O.kst_date(o["created_at"]),
            "symbol": o["symbol"],
            "name": o["name"] or name_of(o["symbol"]),
            "side": o["side"],
            "status": o["status"],
            "status_text": ORDER_STATUS.get(o["status"], ""),
            "qty": o["qty"],
            "filled_qty": o["filled_qty"],
            "unfilled_qty": max(o["qty"] - o["filled_qty"], 0),
            "limit_price": num(o["limit_price"]),
            "avg_fill_price": num(o["avg_fill_price"]),
            "slippage_pct": num(o["slippage_pct"], 4),
            "fill_source": o["fill_source"],
            "message": neutral(o["message"]),
            "cycle_id": o["cycle_id"],
        }
        for o in rows[:n]
    ]
    danger = [o for o in rows if o["status"] in ("UNKNOWN", "LOST")]
    by: dict[str, int] = {}
    for o in rows:
        by[o["status"]] = by.get(o["status"], 0) + 1
    data = {"since": start, "total": len(rows), "by_status": by, "orders": shown}
    warn = _warn(data, td.stale_warning(acc["asof"]))
    summary = f"{start} 이후 조건에 맞는 주문은 {len(rows)}건입니다."
    if danger:
        data["warning"] = f"UNKNOWN·LOST 주문 {len(danger)}건은 증권사 화면에서 직접 확인해야 합니다."
        summary += " 주의: " + data["warning"]
    return out("get_orders", data, summary + warn, acc["asof"])


# ── 성과 ────────────────────────────────────────────────────────────────
def get_performance(td: TradingData, ctx: ServerContext, period: str = "1m") -> dict:
    today = td.today()
    start = {
        "1w": today - timedelta(days=7),
        "1m": today - timedelta(days=30),
        "ytd": today.replace(month=1, day=1),
        "all": None,
    }[period]
    with td.open(ctx.user_id) as db:
        p = Q.performance(db, start.isoformat() if start else None)
    rets = [d["return_pct"] for d in p["daily"]]
    sharpe = None
    if len(rets) >= 20:
        mean = sum(rets) / len(rets)
        sd = (sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)) ** 0.5
        sharpe = num(mean / sd * 252**0.5) if sd else None
    best = max(p["daily"], key=lambda d: d["return_pct"], default=None)
    worst = min(p["daily"], key=lambda d: d["return_pct"], default=None)
    data = {
        "period": period,
        "start": p["start"],
        "end": p["end"],
        "days": p["days"],
        "start_equity": num(p["start_equity"]),
        "end_equity": num(p["end_equity"]),
        "profit": num(p["end_equity"] - p["start_equity"]) if p["days"] >= 2 else None,
        "return_pct": num(p["return_pct"]),
        "max_drawdown_pct": num(p["max_drawdown_pct"]),
        "sharpe": sharpe,
        "best_day": best and {"date": best["date"], "return_pct": num(best["return_pct"])},
        "worst_day": worst and {"date": worst["date"], "return_pct": num(worst["return_pct"])},
        "fills": p["fills"],
        "avg_slippage_pct": num(p["avg_slippage_pct"], 4),
        "baseline": None,
        "notes": ["기준선(단순 보유) 대비 성과는 기록되지 않아 알 수 없습니다."],
    }
    if sharpe is None:
        data["notes"].append("샤프 비율은 일별 수익률이 20개 이상일 때만 계산합니다.")
    warn = _warn(data, td.stale_warning(p["end"])) if p["end"] else ""
    if p["return_pct"] is None:
        summary = f"기록이 {p['days']}일뿐이라 수익률을 계산할 수 없습니다."
    else:
        summary = f"{p['start']}부터 {p['end']}까지 수익률 {num(p['return_pct'])}%, 최대 낙폭 {num(p['max_drawdown_pct'])}%, 체결 {p['fills']}건입니다."  # fmt: skip
    return out("get_performance", data, summary + warn, p["end"])


# ── 전략 ────────────────────────────────────────────────────────────────
def _pct(v):
    return num(float(v) * 100) if v is not None else None


def _backtest(spec) -> dict | None:
    b = spec.backtest_result
    if b is None:
        return None
    b = b if isinstance(b, dict) else b.model_dump(mode="json")
    m, base = b["metrics"], (b["metrics"].get("baseline_buy_and_hold") or {}).get("equity") or {}
    e, t = m.get("equity") or {}, m.get("trades") or {}
    return {
        "start": b["period"]["start"],
        "end": b["period"]["end"],
        "total_return_pct": _pct(e.get("total_return")),
        "cagr_pct": _pct(e.get("cagr")),
        "mdd_pct": _pct(e.get("mdd")),
        "sharpe": num(e.get("sharpe")),
        "trades": t.get("trades"),
        "win_rate_pct": _pct(t.get("win_rate")),
        "buy_and_hold_return_pct": _pct(base.get("total_return")),
        "buy_and_hold_mdd_pct": _pct(base.get("mdd")),
        "passed": (b.get("verdict") or {}).get("passed"),
        "note": "과거 데이터 검증 결과이며 앞으로의 수익을 뜻하지 않습니다.",
    }


def _model(td: TradingData, model_id: str | None) -> dict | None:
    try:
        meta = ml_registry.load_meta(model_id, td.model_root) if model_id else ml_registry.latest(td.model_root)
    except ml_registry.ModelError:
        return {"model_id": model_id, "note": "모델 파일을 찾을 수 없습니다."}
    if not meta:
        return None
    ic = (meta.get("validation") or {}).get("ic") or {}
    return {
        "model_id": meta.get("model_id"),
        "type": meta.get("type"),
        "adopted": meta.get("adopted"),
        "adopted_text": "채택됨" if meta.get("adopted") else "불채택 — 매매 판단에 쓰지 않습니다",
        "trained_until": meta.get("trained_until"),
        "ic_mean": num(ic.get("ic_mean"), 4),
        "ic_positive_pct": _pct(ic.get("ic_positive_ratio")),
        "checks": [
            {"name": c["name"], "value": num(c["value"], 4), "threshold": c["threshold"], "ok": c["ok"]}
            for c in (meta.get("verdict") or {}).get("checks", [])
        ],
    }


def get_strategy_info(td: TradingData, ctx: ServerContext, spec_id: str | None = None) -> dict:
    with td.open(ctx.user_id) as db:
        info = Q.strategy_info(db)
        acc = Q.account_status(db)
    ref = spec_id or info.get("spec_id") or info.get("strategy_id")
    data: dict = {"spec_id": ref, "signal_mode": info.get("signal_mode"), "in_use": info.get("spec_id")}
    model_id = None
    if ref:
        sid, _, ver = ref.partition("@")
        try:
            # 사이클이 쓴 버전 그대로(최신본이 아니라) 읽는다
            spec = specs.load_version(sid, int(ver.lstrip("v")) if ver else None, td.spec_root)
        except (specs.SpecError, ValueError) as e:
            known = sorted({r["id"] for r in specs.list_specs(td.spec_root) if r["version"]})
            raise ToolInputError(
                f"전략 '{ref}' 을 찾을 수 없습니다({e}). 저장된 전략: {', '.join(known) or '없음'}"
            ) from e
        model_id = spec.ml.model_id if spec.ml.enabled else None
        data |= {
            "spec_id": f"{spec.id}@{spec.version}",
            "name": getattr(spec, "name", None),
            "status": spec.status,
            "entry_expr": spec.entry,
            "exit_expr": spec.exit,
            "params": {k: num(v, 4) for k, v in spec.params.items()},
            "universe_count": len(spec.universe),
            "max_symbols": spec.position_sizing.max_symbols,
            "stop_loss_pct": num(spec.stops.stop_loss_pct),
            "acceptance": spec.acceptance.model_dump(mode="json"),
            "ml_enabled": spec.ml.enabled,
            "backtest": _backtest(spec),
        }
        summary = f"전략 {data['spec_id']}의 매수 조건은 {spec.entry}, 청산 조건은 {spec.exit} 입니다."
    else:
        summary = "사용 중인 저장 전략이 없습니다(기본 지표 신호로 판단)."
    data["model"] = _model(td, model_id)
    if data["model"]:
        summary += f" 최근 ML 모델은 {data['model'].get('adopted_text') or '상태 미상'}."
    return out("get_strategy_info", data, summary, acc["asof"], spec_id=data["spec_id"])


# ── 차트 모양 ───────────────────────────────────────────────────────────
def get_chart_patterns(td: TradingData, ctx: ServerContext, symbol: str) -> dict:
    sym = resolve_symbol(symbol)
    name, got = name_of(sym), td.candles(sym)
    now = td.clock().astimezone(KST)
    bars = got.get("candles") or []
    if (now.hour, now.minute) < CLOSE:  # 아직 끝나지 않은 오늘 봉은 모양이 정해지지 않았다
        bars = [b for b in bars if datetime.fromtimestamp(b["time"], KST).date() < now.date()]
    data = patterns.summarize(bars)
    source = got.get("source") or "unknown"
    if data is None:
        return out("get_chart_patterns", None, f"{name}: 시세가 모자라 차트 모양을 찾지 못했습니다.", "", market=source)
    data = {"symbol": sym, "name": name} | data
    if source == "mock":
        data["mock_warning"] = "가짜 시세(mock)로 계산한 결과입니다. 실제 시장과 다릅니다."
    warn = _warn(data, td.stale_warning(data["price_date"]))
    found = [f"{p['name']}({p['date']})" for p in data["candle_patterns"]]
    found += [f"{g['name']} {g['gap_pct']}%({g['date']})" for g in data["gaps"]]
    found += data["events"]
    text = f"{name}의 {data['price_date']} 일봉 기준: {', '.join(found[:4]) or '눈에 띄는 모양 없음'}. {patterns.NOTE}"
    text += f" 주의: {data['mock_warning']}" if source == "mock" else ""
    return out("get_chart_patterns", data, text + warn, data["price_date"], market=source)


# ── 뉴스 감성 ───────────────────────────────────────────────────────────
NEWS_STALE_HOURS = 72
NEWS_NOTE = "뉴스 제목의 어조를 모델이 매긴 점수(-1~1)이며 주가 전망이 아니고, 매매 판단에도 쓰이지 않습니다."


def get_news_sentiment(td: TradingData, ctx: ServerContext, symbol: str) -> dict:
    """감성 이력은 트레이딩 M7-C 가 만든다. queries.news_sentiment(db, symbol) 은 최신순
    [{"date", "score", "n", "model", "collected_at"}] 을 돌려주기로 한다. 아직 없으면 '기록 없음'."""
    sym = resolve_symbol(symbol)
    name, query = name_of(sym), getattr(Q, "news_sentiment", None)
    rows = []
    if query:
        with td.open(ctx.user_id) as db:
            rows = query(db, sym)
    if not rows:
        return out("get_news_sentiment", None, f"{name}: 뉴스 감성을 수집한 기록이 없습니다.", "")
    keep = [{k: r[k] for k in ("date", "n", "model", "collected_at")} | {"score": num(r["score"], 3)} for r in rows[:5]]
    last = keep[0]
    data = {"symbol": sym, "name": name, "n": last["n"], "collected_at": kst_iso(last["collected_at"]), "days": keep}
    data["note"] = NEWS_NOTE
    age = td.clock() - datetime.fromisoformat(data["collected_at"])
    hours = int(age.total_seconds() // 3600)
    warn = _warn(data, f"수집한 지 {hours}시간이 지났습니다." if hours > NEWS_STALE_HOURS else None)
    text = f"{name}의 {last['date']} 뉴스 감성 {last['score']} (기사 {last['n']}건, 수집 {data['collected_at'][:16]}). {NEWS_NOTE}"
    return out("get_news_sentiment", data, text + warn, last["collected_at"])


# ── 리밸런싱 ────────────────────────────────────────────────────────────
REBALANCE_STATUS = {
    "proposed": "제안됨, 승인 대기",
    "placing_sells": "매도 주문 중",
    "selling": "매도 체결 대기",
    "placing_buys": "매수 주문 중",
    "buying": "매수 체결 대기",
    "done": "끝남",
    "incomplete": "일부만 체결되고 끝남",
    "failed": "실패",
    "rejected": "거절됨",
    "expired": "승인 기한이 지남",
}
REBALANCE_METHOD = {"erc": "위험 기여도 균등", "inverse_vol": "역변동성", "min_variance": "최소분산"}


def get_rebalance_history(td: TradingData, ctx: ServerContext, n: int = 3) -> dict:
    with td.open(ctx.user_id) as db:
        runs = Q.rebalance_history(db, n)
    rows = []
    for r in runs:
        weights = []
        for s in sorted({*r["before"], *r["target"], *(r["after"] or {})}):
            w = {k: num((r[k] or {}).get(s, 0)) if r[k] is not None else None for k in ("before", "target", "after")}
            weights.append({"name": "현금" if s == "CASH" else name_of(s), **{f"{k}_pct": v for k, v in w.items()}})
        weights.sort(key=lambda w: -(w["target_pct"] or 0))
        rows.append(
            {
                "id": r["id"],
                "created_at": kst_iso(r["created_at"]),
                "finished_at": kst_iso(r["finished_at"]),
                "status": r["status"],
                "status_text": REBALANCE_STATUS.get(r["status"], r["status"]),
                "trigger": r["trigger"],
                "method": REBALANCE_METHOD.get(r["method"], r["method"]),
                "max_drift_pct": num(r["max_drift_pct"]),
                "core_value": num(r["nav"]),
                "weights": weights,
                "proposed_count": len(r["proposed_orders"]),
                "order_count": len(r["orders"]),
                "filled_count": sum(o["status"] == "FILLED" for o in r["orders"]),
                "note": r["note"],
            }
        )
    if not rows:
        return out("get_rebalance_history", [], "리밸런싱 기록이 없습니다.", "")
    last = rows[0]
    text = f"최근 리밸런싱 #{last['id']}({last['created_at'][:10]})은 '{last['status_text']}' 상태이고, 목표와 가장 많이 벌어진 종목의 차이는 {last['max_drift_pct']}%p 였습니다."
    return out("get_rebalance_history", rows, text, runs[0]["created_at"])
