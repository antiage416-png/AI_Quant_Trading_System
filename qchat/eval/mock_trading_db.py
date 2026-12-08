"""평가·테스트용 Mock 트레이딩 DB: 고정 시드로 만든 10거래일. 실제 매매 기록이 아니다.

주문 FILLED·PARTIALLY_FILLED·REJECTED·UNKNOWN·LOST, 생략(섹터 상한·쿨다운·일손실·현금), 비상정지 1회가 들어 있다.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from qts.calendar import load_calendar
from qts.data.universe import STOCK_MAP
from qts.store.store import Store

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 4, 16, 0, tzinfo=KST)  # 평가 때의 '지금'
USER, CAPITAL, SPEC, MODEL = "local", 10_000_000, "ma-cross-basic@1", "ridge-20261204-071855"
LIMITS = {"daily_loss_limit_pct": 3.0, "max_position_pct": 30.0, "max_orders_per_day": 20, "cooldown_min": 30}
PRICES = {
    "005930.KS": 72_000,
    "000660.KS": 250_000,
    "042700.KS": 95_000,
    "035420.KS": 210_000,
    "035720.KS": 45_000,
    "090430.KS": 130_000,
    "058470.KQ": 48_000,
    "192820.KS": 160_000,
    "259960.KS": 300_000,
}
# (거래일 순번, 종목, 방향, 수량, 주문 상태)
TRADES = [
    (0, "000660.KS", "buy", 10, "FILLED"),
    (1, "090430.KS", "buy", 15, "FILLED"),
    (2, "035720.KS", "buy", 30, "REJECTED"),
    (4, "058470.KQ", "buy", 20, "UNKNOWN"),
    (5, "192820.KS", "buy", 6, "LOST"),
    (7, "000660.KS", "sell", 4, "FILLED"),
    (8, "035420.KS", "buy", 8, "PARTIALLY_FILLED"),
    (9, "042700.KS", "buy", 12, "FILLED"),
]
PARTIAL = 5
SKIPS = [
    (1, "005930.KS", "sector_cap", "반도체 섹터 비중 52.4% > 상한 50%"),
    (3, "035420.KS", "cooldown", "같은 종목·방향 쿨다운 30분 이내"),
    (6, "259960.KS", "daily_loss_limit", "일손실 한도 초과로 매수하지 않음"),
    (9, "005930.KS", "sector_cap", "반도체 섹터 비중 51.2% > 상한 50%"),
    (9, "259960.KS", "cash", "주문가능 현금 부족"),
]
HALT_DAY, SHOCK = 6, {"000660.KS": -0.09, "090430.KS": -0.06}
SHAP = [
    ["ret_20", 0.0041, "20일 수익률", 0.123, "20일 수익률 +12.30%(1개월 상승 추세) → 예측을 높임"],
    ["rsi14", -0.0018, "RSI(14)", 66.4, "RSI(14) 66.4(중립 구간) → 예측을 낮춤"],
    ["volume_ratio", 0.0012, "거래량/20일 평균", 1.92, "거래량/20일 평균 1.92배(거래량 급증) → 예측을 높임"],
    ["vol_20", -0.0007, "20일 변동성", 0.031, "20일 변동성 3.10%(높음) → 예측을 낮춤"],
    ["ma_gap_60", 0.0005, "60일선 괴리", 0.084, "60일선 괴리 +8.40%(60일선 위) → 예측을 높임"],
]


_AT = "2026-11-{}T00:30:00+00:00"
# (계기, 상태, 원금, 평가액, 최대 이탈, 전, 목표, 후, 주문안, 만든 시각, 승인, 끝, 갱신)
REBALANCES = [
    ("time", "done", 5_000_000, 5_000_000, 31.0,
     {"005930.KS": 0, "035420.KS": 0, "CASH": 100}, {"005930.KS": 60, "035420.KS": 35, "CASH": 5},
     {"005930.KS": 58.4, "035420.KS": 33.6, "CASH": 8},
     [{"symbol": "005930.KS", "side": "buy", "qty": 40}, {"symbol": "035420.KS", "side": "buy", "qty": 8}],
     _AT.format(24), _AT.format(24), _AT.format(25), _AT.format(25)),
    ("drift", "proposed", 5_000_000, 5_120_000, 6.3,
     {"005930.KS": 64.3, "035420.KS": 28.9, "CASH": 6.8}, {"005930.KS": 58, "035420.KS": 37, "CASH": 5}, None,
     [{"symbol": "005930.KS", "side": "sell", "qty": 4}, {"symbol": "035420.KS", "side": "buy", "qty": 2}],
     _AT.format(30), None, None, _AT.format(30)),
]  # fmt: skip


def candles(symbol: str) -> dict:
    """가짜 일봉 130개(마지막 = 12-04). 마지막에서 셋째 봉에 갭 상승, 마지막 봉은 도지·거래량 급증."""
    end = datetime(2026, 12, 4, 9, tzinfo=KST)
    dates, d = [], end
    while len(dates) < 130:
        if d.weekday() < 5:
            dates.insert(0, d)
        d -= timedelta(days=1)
    base, bars = PRICES.get(symbol, 50_000), []
    for i, d in enumerate(dates):
        c = base * (1 + 0.04 * ((i % 20) / 20 if i % 40 < 20 else 1 - (i % 20) / 20))
        bars.append({"time": int(d.timestamp()), "open": c * 0.997, "high": c * 1.006, "low": c * 0.994, "close": c, "volume": 100_000})  # fmt: skip
    prev = bars[-4]["high"]
    for k, (o, h, lo, c) in enumerate([(1.03, 1.045, 1.028, 1.04), (1.04, 1.05, 1.035, 1.045), (1.045, 1.06, 1.03, 1.0455)]):  # fmt: skip
        bars[-3 + k] |= {"open": prev * o, "high": prev * h, "low": prev * lo, "close": prev * c}
    bars[-1]["volume"] = 400_000
    bars = [{k: round(v) for k, v in b.items()} for b in bars]
    return {"symbol": symbol, "candles": bars, "source": "fixture"}


def days() -> list[str]:
    return [d.isoformat() for d in load_calendar().trading_days("2026-11-23", "2026-12-04")]


def cycle_id(day: int) -> str:
    return f"{days()[day]}T09:00:30+09:00#1"


def _coid(*parts) -> str:
    return "coid-" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:20]


def _utc(day: str, hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime.fromisoformat(f"{day}T{hh:02}:{mm:02}:{ss:02}+09:00").astimezone(UTC)


def build(path: Path, seed: int = 7) -> dict:
    """DB 를 새로 만들고 평가가 쓸 사실(facts)을 돌려준다."""
    Path(path).unlink(missing_ok=True)
    store = Store(Path(path), USER, CAPITAL)
    rng, dates = random.Random(seed), days()
    price = dict(PRICES)
    cash, held, prev = float(CAPITAL), {}, float(CAPITAL)
    facts: dict = {"days": dates, "equity": [], "price": [], "daily_pnl": []}
    conn = store.conn
    for i, day in enumerate(dates):
        for s in price:
            drift = SHOCK.get(s, 0.0) if i == HALT_DAY else rng.uniform(-0.012, 0.015)
            price[s] = round(price[s] * (1 + (drift if i else 0)) / 100) * 100
        start = _utc(day, 9, 0, 30)
        before = cash + sum(q * price[s] for s, (q, _) in held.items())
        pnl = round((before / prev - 1) * 100, 2)
        halted = i == HALT_DAY
        cid, cands, coids = cycle_id(i), [], []
        trades = {s: (side, q, st) for d, s, side, q, st in TRADES if d == i}
        skips = {s: (code, text) for d, s, code, text in SKIPS if d == i}
        order = rng.sample(list(price), len(price))
        for s, p in price.items():
            side, qty, status = trades.get(s, (None, 0, None))
            decision = side.upper() if side else "BUY" if s in skips else "HOLD" if s in held else "NONE"
            bull = decision in ("BUY", "HOLD")
            short, long = round(p * (1.012 if bull else 0.984), 1), round(p * (0.991 if bull else 1.006), 1)
            rank = order.index(s) + 1
            reasons = [f"전략 ma-cross-basic v1: entry={bull} exit={not bull}"]
            if s in skips:
                reasons.append(f"생략({skips[s][0]}): {skips[s][1]}")
            ord_info = None
            if side:
                coid = _coid(cid, s, side)
                coids.append(coid)
                ord_info = {"client_order_id": coid, "status": "ACCEPTED", "limit_price": float(p)}
                filled = {"FILLED": qty, "PARTIALLY_FILLED": PARTIAL}.get(status, 0)
                slip = 0.12 if side == "buy" else -0.05
                msg = {
                    "REJECTED": "주문가능금액 부족",
                    "UNKNOWN": "전송 결과 미확인",
                    "LOST": "주문 목록에서 찾지 못함",
                }
                at = (start + timedelta(seconds=10)).isoformat()
                conn.execute(
                    "INSERT INTO orders (user_id, client_order_id, symbol, name, side, qty, limit_price, price, status,"
                    " filled_qty, avg_fill_price, slippage_pct, fill_source, origin, reason, cycle_id, message,"
                    " environment, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (USER, coid, s, STOCK_MAP[s]["name"], side, qty, p, p, status, filled, p if filled else None,
                     slip if filled else None, "broker" if filled else None, "auto", reasons[0], cid,
                     msg.get(status, ""), "mock", at, at),
                )  # fmt: skip
                sign = 1 if side == "buy" else -1
                if filled:
                    q0, a0 = held.get(s, (0, 0.0))
                    q1 = q0 + sign * filled
                    avg = (q0 * a0 + filled * p) / q1 if sign > 0 else a0
                    held[s] = (q1, round(avg, 2))
                    cash -= sign * filled * p
            cands.append(
                {
                    "symbol": s,
                    "name": STOCK_MAP[s]["name"],
                    "price": float(p),
                    "rule": {
                        "entry": bull,
                        "exit": not bull,
                        "state": int(bull),
                        "score": None,
                        "action": {"BUY": "매수", "SELL": "매도", "HOLD": "보유", "NONE": "관망"}[decision],
                        "expr_values": {
                            "entry_expr": "sma(close, short) > sma(close, long)",
                            "exit_expr": "sma(close, short) < sma(close, long)",
                            "params": {"short": 5, "long": 20},
                            "variables": {"sma(close, short)": short, "sma(close, long)": long},
                        },
                    },
                    "ml": {
                        "score": round(1 - (rank - 1) / (len(price) - 1), 4),
                        "rank": rank,
                        "of": len(price),
                        "pred": 0.01,
                        "model_id": MODEL,
                        "trained_until": "2025-11-21",
                        "shap_top": SHAP if (i, s) == (9, "042700.KS") else [],
                        "shap_base": None,
                        "shap_method": "linear" if (i, s) == (9, "042700.KS") else None,
                    },
                    "decision": decision,
                    "qty": qty,
                    "sizing": {
                        "budget_qty": qty + 9,
                        "atr_rule": qty,
                        "weight_cap": qty + 14,
                        "cash_cap": qty + 20,
                        "binding": "atr_rule",
                        "final": qty,
                    }
                    if side == "buy"
                    else None,
                    "order": ord_info,
                    "reasons": reasons,
                }
            )
        value = sum(q * price[s] for s, (q, _) in held.items())
        equity = cash + value
        positions = {s: {"broker_qty": q, "avg_price": a, "current_price": float(price[s]), "name": STOCK_MAP[s]["name"]}
                     for s, (q, a) in held.items()}  # fmt: skip
        log = {
            "schema_version": 2,
            "cycle_id": cid,
            "mode": "mock",
            "spec_id": SPEC,
            "signal_mode": "spec",
            "dry_run": False,
            "time": start.strftime("%Y-%m-%d %H:%M:%S"),
            "data": {
                "source": "mock",
                "asof": dates[i - 1] if i else "2026-11-20",
                "symbols": len(price),
                "failed": [],
            },
            "candidates": cands,
            "risk": {
                "skipped": [{"symbol": s, "side": "buy", "reason": c, "detail": t} for s, (c, t) in skips.items()],
                "daily_pnl_pct": pnl,
                "halt": halted,
                "limits": LIMITS,
            },
            "orders": coids,
            "duration_ms": 800 + i,
            "errors": ["일손실 한도 초과로 비상정지"] if halted else [],
            "account": {
                "source": "broker",
                "environment": "mock",
                "cash_balance": cash,
                "holdings_value": value,
                "total_equity": equity,
                "initial_capital": CAPITAL,
                "pnl_pct": round((equity / CAPITAL - 1) * 100, 2),
                "bot_positions": positions,
            },
            "settings": {"mode": "mock", "strategy": {"id": "ma-cross-basic", "version": 1, "applied": True}},
        }
        conn.execute(
            "INSERT INTO cycles (user_id, cycle_id, time, mode, dry_run, payload, created_at) VALUES (?,?,?,?,0,?,?)",
            (USER, cid, log["time"], "mock", json.dumps(log, ensure_ascii=False), start.isoformat()),
        )
        metrics = {"metrics": {"asof": day, "confidence": 0.95, "observations": 250, "var_pct": round(1.4 + i * 0.07, 2),
                   "cvar_pct": round(2.1 + i * 0.08, 2), "hhi": round(sum((q * price[s] / value) ** 2 for s, (q, _) in held.items()), 4)}} if value else {}  # fmt: skip
        conn.execute(
            "INSERT INTO snapshots (user_id, date, cash, holdings_value, total_equity, positions, risk, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (USER, day, cash, value, equity, "{}", json.dumps(metrics), _utc(day, 15, 40).isoformat()),
        )
        if halted:
            for kind, detail, hh in (("halt", {"reason": f"일손실 한도 초과: 당일 {pnl}%"}, 9), ("resume", {"reason": "원인 확인 후 재개"}, 17)):  # fmt: skip
                conn.execute("INSERT INTO events (user_id, time, kind, detail) VALUES (?,?,?,?)",
                             (USER, _utc(day, hh, 1).isoformat(), kind, json.dumps(detail, ensure_ascii=False)))  # fmt: skip
            alert = {"title": "비상정지", "message": f"일손실 한도 초과: 당일 {pnl}% (한도 -3.0%)"}
            conn.execute("INSERT INTO events (user_id, time, kind, detail) VALUES (?,?,?,?)",
                         (USER, _utc(day, 9, 1).isoformat(), "alert", json.dumps(alert, ensure_ascii=False)))  # fmt: skip
        prev = equity
        facts["equity"].append(equity)
        facts["price"].append(dict(price))
        facts["daily_pnl"].append(pnl)
    for row in REBALANCES:
        conn.execute(
            "INSERT INTO rebalance_runs (user_id, environment, trigger, status, method, capital, nav, max_drift_pct, before,"
            " target, after, plan, created_at, approved_at, finished_at, updated_at) VALUES (?,'mock',?,?,'erc',?,?,?,?,?,?,?,?,?,?,?)",
            (USER, *row[:5], *(json.dumps(x) if x is not None else None for x in row[5:9]), *row[9:]),
        )
    conn.commit()
    store.close()
    return facts | {"cash": cash, "held": held}
