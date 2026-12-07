"""백테스트-실거래 괴리 리포트 `qts drift` (PRD F-V7).

같은 기간·같은 스펙으로 백테스트를 돌려(신호일 종가 → 다음 거래일 시가 체결) 실제 주문과 (날짜, 종목, 방향)으로 맞춘다.
  슬리피지  실제 평균 체결가 vs 백테스트 예상 체결가(시가 ± 비용 파일 슬리피지). + = 실제가 불리
  미체결률  1 − 체결 수량 / 주문 수량
  수익률 차  실제 일별 자산 − 백테스트 자산(같은 시작·끝 날짜, 백테스트 시작 자본 = 실제 시작 자산)
백테스트는 기간 시작을 무보유로 보므로, 이미 보유한 채 시작한 기간은 수량·수익률 차이가 커질 수 있다.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

from ..backtest.costs import fill_price, load_costs
from ..backtest.data import load_inputs, warmup_days_for
from ..backtest.engine import BacktestParams, DataMissingError, _dec, run_backtest
from ..broker import orders as O
from ..calendar import load_calendar, to_date
from ..data.universe import STOCK_MAP
from ..engine.execution import REBALANCE, slippage_pct
from ..strategy.signal import build_spec_signals


def _actual_equity(store, env: str, start: date, end: date) -> dict[date, float]:
    return {
        to_date(s["date"]): float(s["total_equity"])
        for s in store.snapshots()
        if s["risk"].get("environment") == env and start <= to_date(s["date"]) <= end
    }


def _dist(values: list[float]) -> dict | None:
    if not values:
        return None
    q = np.percentile(values, [5, 50, 95])
    return {
        "n": len(values),
        "mean": round(fmean(values), 4),
        "p5": round(float(q[0]), 4),
        "median": round(float(q[1]), 4),
        "p95": round(float(q[2]), 4),
        "worst": round(max(values), 4),
    }


def build_drift(store, spec, settings, start, end, *, environment: str, inputs: tuple | None = None) -> dict:
    s, e = to_date(start), to_date(end)
    if s > e:
        raise ValueError("시작일이 종료일보다 늦습니다.")
    notes: list[str] = []
    costs = load_costs(settings.costs_path)
    book = O.OrderBook(store, environment)
    period = [o for o in book.list() if s <= to_date(o.day) <= e]
    actual = [o for o in period if o.origin != REBALANCE]  # 코어 주문은 스펙 백테스트와 비교할 대상이 아니다
    if len(actual) < len(period):
        notes.append("기간에 리밸런싱 코어 주문이 있음 — 주문 비교에서는 뺐지만 실제 수익률에는 코어 몫이 섞여 있다")
    symbols = list(dict.fromkeys([*spec.universe, *(o.symbol for o in actual if o.symbol in STOCK_MAP)]))
    cal = inputs[1] if inputs else load_calendar(settings.holidays_path)
    b_start = cal.previous_trading_day(s) or s  # 첫날 시가에 체결될 신호는 그 전 거래일 종가에서 나온다
    if inputs is None:
        warm = warmup_days_for(spec.lookback_bars())
        inputs = load_inputs(settings, symbols, b_start, e, warmup_days=warm)
    panel = inputs[0]

    equity = _actual_equity(store, environment, s, e)
    capital = equity[min(equity)] if equity else float(settings.initial_capital)
    bt = None
    try:
        sub = panel.select(spec.universe)
        state, score = build_spec_signals(sub, spec, strict=True)
        params = BacktestParams.from_settings(replace(settings, initial_capital=capital), spec.to_dict())
        bt = run_backtest(
            state, sub, spec.to_dict(), costs, b_start, e, params=params, calendar=cal, scores=score, baseline=False
        )
    except (DataMissingError, ValueError) as exc:
        notes.append(f"백테스트를 돌리지 못해 예상 수량·수익률 없이 시가와만 비교: {exc}")
    expected = {(o["date"], o["symbol"], o["side"]): o for o in (bt.orders if bt else []) if o["status"] == "filled"}

    def expected_price(day: date, symbol: str, side: str) -> float | None:
        ts = pd.Timestamp(day)
        if symbol not in panel.symbols or ts not in panel.open.index:
            return None
        px = panel.open.at[ts, symbol]
        return None if pd.isna(px) or px <= 0 else float(fill_price(_dec(float(px)), side, costs.slippage_rate))

    rows = []
    seen = set()
    for o in actual:
        day = to_date(o.day)
        key = (day, o.symbol, o.side)
        exp = expected.get(key)
        seen.add(key)
        px = expected_price(*key)
        avg = o.avg_fill_price if o.filled_qty > 0 else None
        rows.append(
            {
                "date": day.isoformat(),
                "symbol": o.symbol,
                "side": o.side,
                "status": o.status,
                "expected_qty": exp["qty"] if exp else (0 if bt else None),
                "ordered_qty": o.qty,
                "filled_qty": o.filled_qty,
                "expected_price": None if px is None else round(px, 2),
                "fill_price": avg,
                "slippage_pct": slippage_pct(o.side, px, avg),
                "fill_source": o.fill_source,
            }
        )
    for (day, sym, side), exp in expected.items():
        if (day, sym, side) not in seen:
            rows.append(
                {
                    "date": day.isoformat(),
                    "symbol": sym,
                    "side": side,
                    "status": "주문 없음",
                    "expected_qty": exp["qty"],
                    "ordered_qty": 0,
                    "filled_qty": 0,
                    "expected_price": round(float(exp["fill_price"]), 2),
                    "fill_price": None,
                    "slippage_pct": None,
                    "fill_source": None,
                }
            )
    rows.sort(key=lambda r: (r["date"], r["symbol"], r["side"]))

    slips = [r["slippage_pct"] for r in rows if r["slippage_pct"] is not None]
    ordered = sum(o.qty for o in actual)
    filled = sum(o.filled_qty for o in actual)
    returns = None
    if bt is not None and len(equity) >= 2:
        d0, d1 = min(equity), max(equity)
        curve = {r.date: float(r.equity) for r in bt.equity.itertuples()}
        if d0 in curve and d1 in curve:
            a, b = equity[d1] / equity[d0] - 1, curve[d1] / curve[d0] - 1
            returns = {
                "from": d0.isoformat(),
                "to": d1.isoformat(),
                "actual_pct": round(a * 100, 4),
                "backtest_pct": round(b * 100, 4),
                "diff_pct": round((a - b) * 100, 4),
            }
    if returns is None:
        notes.append("수익률 비교 불가 — 일별 자산 기록이 2일 이상 필요")
    inferred = sum(1 for r in rows if r["fill_source"] == "inferred")
    if inferred:
        notes.append(f"체결 {inferred}건은 보유수량 변화로 추정한 체결가(모의투자 특성) — 슬리피지가 부정확할 수 있음")
    return {
        "from": s.isoformat(),
        "to": e.isoformat(),
        "environment": environment,
        "spec": f"{spec.id}@{spec.version}",
        "compared": len(slips),
        "slippage_pct": _dist(slips),
        "orders": len(actual),
        "unfilled_orders": sum(o.filled_qty == 0 for o in actual),
        "unfilled_qty_rate": round(1 - filled / ordered, 4) if ordered else None,
        "only_backtest": sum(r["status"] == "주문 없음" for r in rows),
        "only_actual": sum(r["expected_qty"] == 0 for r in rows),
        "returns": returns,
        "notes": notes,
        "rows": rows,
    }


def to_markdown(d: dict) -> str:
    def num(v, fmt):
        return "-" if v is None else format(v, fmt)

    sl = d["slippage_pct"]
    lines = [
        f"# 괴리 리포트 {d['from']} ~ {d['to']} ({d['environment']}, {d['spec']})",
        "",
        f"- 주문 {d['orders']}건, 전혀 체결되지 않은 주문 {d['unfilled_orders']}건, "
        f"수량 기준 미체결률 {num(d['unfilled_qty_rate'], '.1%')}",
        f"- 백테스트에만 있는 주문 {d['only_backtest']}건, 실제에만 있는 주문 {d['only_actual']}건",
    ]
    if sl:
        lines.append(
            f"- 슬리피지(+ = 불리, {sl['n']}건): 평균 {sl['mean']:+.3f}%, 중앙값 {sl['median']:+.3f}%, "
            f"5~95% {sl['p5']:+.3f}~{sl['p95']:+.3f}%, 최악 {sl['worst']:+.3f}%"
        )
    else:
        lines.append("- 슬리피지: 비교할 체결 없음")
    if r := d["returns"]:
        lines.append(
            f"- 수익률({r['from']} ~ {r['to']}): 실제 {r['actual_pct']:+.2f}%, 백테스트 {r['backtest_pct']:+.2f}%, "
            f"차이 {r['diff_pct']:+.2f}%p"
        )
    lines += [f"- 참고: {n}" for n in d["notes"]]
    lines += [
        "",
        "| 날짜 | 종목 | 방향 | 상태 | 예상 수량 | 주문 | 체결 | 예상가 | 체결가 | 슬리피지% |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["rows"]:
        lines.append(
            f"| {r['date']} | {r['symbol']} | {r['side']} | {r['status']} | {num(r['expected_qty'], 'd')} | "
            f"{r['ordered_qty']} | {r['filled_qty']} | {num(r['expected_price'], ',.0f')} | "
            f"{num(r['fill_price'], ',.0f')} | {num(r['slippage_pct'], '+.3f')} |"
        )
    return "\n".join(lines) + "\n"


def write_drift(store, d: dict, out_dir: Path) -> Path:
    """reports/drift-…md·json 저장 + events 기록(readiness 가 본다)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"drift-{d['environment']}-{d['from']}_{d['to']}.md"
    path.write_text(to_markdown(d), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    store.log_event("drift", {k: d[k] for k in ("from", "to", "environment", "spec", "compared")} | {"path": str(path)})
    return path
