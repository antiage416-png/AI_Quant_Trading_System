"""원본 local-py 백테스트(qts.backtest.legacy) vs 엔진 v2 를 **같은 데이터**로 돌려 표로 비교한다.

데이터: mock_panel(결정적 합성 일봉, 합성 평일 달력). 종목마다 단일 종목으로 돌린다(legacy 가 단일 종목 엔진).
조건 맞춤: 초기자본 1,000만, 1회 예산 100만, 같은 신호 규칙(기본 지표 점수 / 스펙), legacy 의 warmup 60봉
이후 첫 날을 v2 의 시작일로 쓴다. 차이는 체결 규칙·비용·포지션 규칙에서 온다(보고서 참조).

    python scripts/compare_legacy_backtest.py [--spec ma-cross-basic] [--years 2]
"""

from __future__ import annotations

import argparse
import time
from decimal import Decimal

from qts import strategy
from qts.backtest.costs import load_costs
from qts.backtest.data import weekday_calendar
from qts.backtest.engine import BacktestParams, run_backtest
from qts.backtest.legacy import run as legacy_run
from qts.data.panel import mock_panel
from qts.data.universe import QUANT_STOCKS
from qts.strategy.signals import build_signals

WARMUP = 60


def legacy_costs(trade_log_all: list[dict], fee_rate: float) -> float:
    return sum(t["price"] * t["quantity"] * fee_rate for t in trade_log_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=None)
    ap.add_argument("--years", type=int, default=2)
    ap.add_argument("--symbols", type=int, default=5)
    args = ap.parse_args()
    spec = strategy.load(args.spec) if args.spec else None
    cal = weekday_calendar(2023, 2025)
    days = cal.trading_days(f"{2025 - args.years}-10-01", "2025-12-30")
    symbols = [x["symbol"] for x in QUANT_STOCKS[: args.symbols]]
    panel = mock_panel(symbols, days)
    start, end = days[WARMUP], days[-1]
    costs = load_costs()
    state, score = build_signals(panel.close, spec)
    params = BacktestParams(per_trade_budget=Decimal("1000000"), max_position_pct=Decimal("100"), max_symbols=1)

    print(
        f"spec={args.spec or '기본 지표 점수'} 기간 {start} ~ {end} ({len(days) - WARMUP}봉), 데이터 hash {panel.data_hash()}"
    )
    print(
        "| 종목 | legacy 수익 | v2 수익 | v2 B&H | legacy MDD | v2 MDD | legacy 체결 | v2 체결(왕복) "
        "| legacy 비용 | v2 비용(수수료+세금) | v2 슬리피지 | legacy 시간 | v2 시간 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot_l = tot_v = 0.0
    for sym in symbols:
        candles = panel.to_candles(sym)
        t0 = time.perf_counter()
        # legacy 는 trade_log 를 마지막 20건만 돌려주므로 비용 합계를 위해 같은 함수를 한 번 더 감싸지 않고
        # 수익률·체결 수만 비교한다. 비용은 체결 수 × 평균 체결금액 × 0.25% 로 추정한다(아래 주석).
        lg = legacy_run(
            sym,
            candles,
            spec,
            initial_capital=10_000_000,
            buy_ratio=1.0,
            sell_ratio=1.0,
            per_trade_budget=1_000_000,
            fee_bps=25.0,
            warmup=WARMUP,
        )
        t1 = time.perf_counter()
        r = run_backtest(
            state[[sym]], panel.select([sym]), spec, costs, start, end, params=params, calendar=cal, scores=score[[sym]]
        )
        t2 = time.perf_counter()
        fills = [o for o in r.orders if o["status"] == "filled"]
        log = lg.get("trade_log") or []
        avg_notional = sum(t["price"] * t["quantity"] for t in log) / len(log) if log else 0.0
        est_legacy_cost = lg["trades"] * avg_notional * 0.0025
        eq, tr = r.metrics["equity"], r.metrics["trades"]
        bh = r.metrics["baseline_buy_and_hold"]["equity"]["total_return"]
        tot_l += t1 - t0
        tot_v += t2 - t1
        print(
            f"| {sym} | {lg['return_pct']:+.2f}% | {eq['total_return'] * 100:+.2f}% | {bh * 100:+.2f}% "
            f"| {lg['max_drawdown_pct']:.2f}% | {eq['mdd'] * 100:.2f}% | {lg['trades']} | {len(fills)}({tr['trades']}) "
            f"| ≈{est_legacy_cost:,.0f} | {tr['total_costs']} | {Decimal(tr['avg_slippage_per_trade']) * tr['trades']:,.0f} "
            f"| {t1 - t0:.2f}s | {t2 - t1:.3f}s |"
        )
    print(f"\n합계 시간: legacy {tot_l:.2f}s / v2 {tot_v:.3f}s")


if __name__ == "__main__":
    main()
