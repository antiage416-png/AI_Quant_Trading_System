# 출처: lumina-invest local-py/lumina_local/cli.py @ 3459717
# 변경: import 경로 변경, SQLite 저장소 사용, --broker / migrate-state 추가, backtest 를 엔진 v2 로 교체(M1).
"""qts CLI (`python -m qts.cli <명령>` 또는 설치 후 `qts <명령>`).

qts signals                              # 지표·시그널만 본다(주문 없음)
qts cycle --dry-run                      # 한 사이클 판단 + 체결 시뮬(장부 변경 없음)
qts cycle --mode paper --broker mock     # 한 사이클 실행(내부 가상 장부 체결)
qts loop --market-hours                  # 주기 루프(장 시간에만)
qts status                               # 계좌·보유·위험관리 상태(SQLite)
qts orders --limit 20                    # 최근 주문
qts backtest 005930.KS                   # 단일 종목 백테스트(구 엔진, M1에서 교체)
qts kill "사유" / resume                  # 비상 정지 / 해제
qts reset                                # 장부 초기화
qts migrate-state data/state.json        # 구 local-py state.json → SQLite 일회성 이전
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from . import strategy
from .broker import build_market_client
from .config import Settings
from .data.market_data import MarketData, is_krx_market_open
from .data.universe import QUANT_STOCKS, STOCK_MAP
from .engine.auto_trade import AutoTrader, summarize
from .risk import risk_guard
from .store import Store, StoreError, migrate_state_file


def _settings_from_args(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    overrides: dict = {}
    for name in ("mode", "broker", "market_data_source", "strategy_id", "symbol_source", "user_id"):
        value = getattr(args, name, None)
        if value:
            overrides[name] = value
    for name in ("cycle_sec", "ai_top_n"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = int(value)
    for name in ("per_trade_budget", "buy_ratio", "sell_ratio", "initial_capital"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = float(value)
    if getattr(args, "symbols", None):
        overrides["selected_symbols"] = args.symbols
        overrides["symbol_source"] = "manual"
    if getattr(args, "aggressive", False):
        overrides["aggressive"] = True
    if getattr(args, "no_aggressive", False):
        overrides["aggressive"] = False
    return replace(s, **overrides).clamped() if overrides else s.clamped()


def _trader(args: argparse.Namespace) -> AutoTrader:
    s = _settings_from_args(args)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return AutoTrader(s)


# ── 명령 ────────────────────────────────────────────────────────────────
def cmd_signals(args) -> int:
    trader = _trader(args)
    cycle_log: dict = {"signals": []}
    indicator_map, price_map = trader.collect_indicators(cycle_log)
    spec = strategy.load(trader.settings.strategy_id) if trader.settings.strategy_id else None
    targets = set(trader.pick_symbols(indicator_map))
    rows = []
    for stock in QUANT_STOCKS:
        symbol = stock["symbol"]
        ind = indicator_map.get(symbol) or {}
        sig = dict(ind.get("signal") or {})
        if spec and sig:
            sig = strategy.apply_to_signal(sig, spec, None, ind)
        rows.append(
            (
                int(sig.get("score", 0) or 0),
                symbol,
                stock["name"],
                price_map.get(symbol),
                sig.get("action", "판단 불가"),
                ", ".join(str(r) for r in (sig.get("reasons") or [])[:3]),
            )
        )
    rows.sort(key=lambda r: r[0], reverse=True)
    print(
        f"시세={trader.settings.market_data_source} 전략={trader.settings.strategy_id or '기본 지표'} "
        f"공격모드={trader.settings.aggressive} / 대상종목={len(targets)}개"
    )
    print(f"{'대상':<4}{'점수':>5} {'종목':<22}{'현재가':>12} {'판단':<8} 근거")
    for score, symbol, name, price, action, reasons in rows:
        mark = " * " if symbol in targets else "   "
        price_text = f"{price:,.0f}" if price else "-"
        print(f"{mark:<4}{score:>5} {symbol} {name:<10}{price_text:>12} {action:<8} {reasons[:70]}")
    return 0


def cmd_cycle(args) -> int:
    trader = _trader(args)
    cycle = trader.run_cycle(dry_run=args.dry_run)
    if args.json:
        print(json.dumps(cycle, ensure_ascii=False, indent=2))
    else:
        summarize(cycle)
        for row in cycle.get("risk", {}).get("skipped") or []:
            print(f"    [생략] {row['side']} {row['symbol']} — {row['reason']}")
    return 0


def cmd_loop(args) -> int:
    trader = _trader(args)
    trader.run_loop(max_cycles=args.max_cycles, dry_run=args.dry_run, market_hours_only=args.market_hours)
    return 0


def cmd_status(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    market = MarketData(s, build_market_client(s))
    price_map: dict[str, float] = {}
    for symbol in store.positions():
        try:
            quote = market.quote(symbol)
            if quote.get("price"):
                price_map[symbol] = float(quote["price"])
        except Exception as exc:
            print(f"  (현재가 조회 실패 {symbol}: {exc} — 평균단가로 평가)")
    acct = store.account_summary(price_map)
    limits = risk_guard.RiskLimits.from_settings(s, store)
    if s.aggressive:
        limits = limits.with_aggressive(s)

    print(
        f"계정 {s.user_id} / mode={s.mode} / 시세={s.market_data_source} / 장운영={'열림' if is_krx_market_open() else '닫힘'}"
    )
    print(f"저장소 {s.db_path}")
    print(
        f"\n[계좌] 원금 {acct['initial_capital']:,.0f} → 총자산 {acct['total_equity']:,.0f}원 "
        f"({acct['pnl_pct']}%)  현금 {acct['cash_balance']:,.0f} / 평가 {acct['holdings_value']:,.0f}"
    )
    positions = store.positions()
    if positions:
        print(f"\n[보유 {len(positions)}종목]")
        for symbol, p in positions.items():
            mark = price_map.get(symbol) or float(p["avg_price"])
            pnl = (mark / float(p["avg_price"]) - 1) * 100 if p["avg_price"] else 0
            print(
                f"  {symbol} {p.get('name') or STOCK_MAP.get(symbol, {}).get('name', ''):<10} "
                f"{int(p['quantity']):>5d}주  평단 {float(p['avg_price']):>10,.0f}  "
                f"현재 {mark:>10,.0f}  {pnl:+.2f}%"
            )
    else:
        print("\n[보유] 없음")

    risk = risk_guard.status(store, limits, acct["total_equity"])
    print(f"\n[위험관리] 비상정지={'ON — ' + (risk['halt_reason'] or '') if risk['kill_switch'] else 'OFF'}")
    print(
        f"  당일손익 {risk['day_pnl_pct']}% (한도 -{limits.daily_loss_limit_pct}%) / "
        f"주문 {risk['orders_today']}건"
        + (f" (잔여 {risk['orders_remaining']})" if risk["orders_remaining"] is not None else "")
    )
    print(f"  종목비중 한도 {limits.max_position_pct}% / 쿨다운 {limits.cooldown_min}분")
    last = store.last_cycle()
    if last:
        print(
            f"\n[마지막 사이클] {last['time']} — 체결 "
            f"{len([t for t in last.get('trades') or [] if t.get('status') == 'filled'])}건"
        )
    return 0


def cmd_orders(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    orders = store.orders(limit=args.limit)
    if not orders:
        print("주문 기록이 없습니다.")
        return 0
    for o in orders:
        print(
            f"{o['time'][:19]} {o['status']:<8} {o['action']:<4} {o['symbol']:>10} "
            f"{o['name']:<10} {o['quantity']:>5}주 @{o['price']:>10,.0f}  {str(o.get('reason'))[:80]}"
        )
    return 0


def _spec_symbols(spec: dict | None, explicit: list[str] | None) -> list[str]:
    """대상 종목: --symbols > 스펙 universe(6자리 코드) > 유니버스 31종목 전체."""
    if explicit:
        return list(explicit)
    codes = [str(c)[:6] for c in ((spec or {}).get("universe") or [])]
    if codes:
        return [x["symbol"] for x in QUANT_STOCKS if x["symbol"][:6] in codes]
    return [x["symbol"] for x in QUANT_STOCKS]


def _pct(x) -> str:
    return "-" if x is None else f"{x * 100:+.2f}%"


def cmd_backtest(args) -> int:
    import time

    from .backtest.costs import load_costs
    from .backtest.data import load_inputs, signals_for
    from .backtest.engine import BacktestParams, DataMissingError
    from .backtest.engine import run_backtest as run_v2
    from .backtest.runs import save_run

    s = _settings_from_args(args)
    spec = strategy.load(s.strategy_id) if s.strategy_id else None
    if s.strategy_id and spec is None:
        print(
            f"전략 스펙을 찾을 수 없습니다: {s.strategy_id} (사용 가능: {', '.join(strategy.available())})",
            file=sys.stderr,
        )
        return 2
    symbols = _spec_symbols(spec, args.symbols)
    costs = load_costs(s.costs_path)
    params = BacktestParams.from_settings(s, spec)
    started = time.perf_counter()
    try:
        panel, calendar, notes = load_inputs(s, symbols, args.start, args.end)
        t_data = time.perf_counter()
        state, score = signals_for(panel, spec)
        t_signal = time.perf_counter()
        result = run_v2(state, panel, spec, costs, args.start, args.end, params=params, calendar=calendar, scores=score)
    except (DataMissingError, ValueError) as exc:
        print(f"백테스트 중단: {exc}", file=sys.stderr)
        return 1
    t_engine = time.perf_counter()
    result.warnings[:0] = notes
    out = None
    if not args.no_save:
        out = save_run(
            result,
            spec,
            costs,
            panel,
            run_root=Path(args.runs_dir) if args.runs_dir else None,
            extra_config={"market_data_source": s.market_data_source, "notes": notes},
        )
    elapsed = time.perf_counter() - started

    m, b = result.metrics, result.metrics.get("baseline_buy_and_hold") or {}
    eq, tr = m["equity"], m["trades"]
    print(
        f"[{(spec or {}).get('strategy_id') or '기본 지표 점수'}] {result.start} ~ {result.end} "
        f"{len(result.symbols)}종목 {eq['bars']}봉 / 시세={s.market_data_source}"
    )
    for w in result.warnings:
        print(f"  ! {w}")
    print(f"{'':<10}{'최종자산':>16}{'총수익':>10}{'CAGR':>9}{'MDD':>9}{'샤프':>7}{'거래':>6}")
    for label, mm, fe in (("전략", eq, m["final_equity"]), ("B&H", b.get("equity") or {}, b.get("final_equity"))):
        if not mm:
            continue
        sharpe = "-" if mm.get("sharpe") is None else f"{mm['sharpe']:.2f}"
        trades = tr["trades"] if label == "전략" else (b.get("trades") or {}).get("trades", 0)
        print(
            f"{label:<10}{float(fe):>16,.0f}{_pct(mm['total_return']):>10}{_pct(mm['cagr']):>9}"
            f"{_pct(mm['mdd']):>9}{sharpe:>7}{trades:>6}"
        )
    payoff = "-" if tr["payoff_ratio"] is None else f"{tr['payoff_ratio']:.2f}"
    hold = "-" if tr["avg_holding_days"] is None else f"{tr['avg_holding_days']:.1f}"
    print(
        f"거래 단위: 승률 {_pct(tr['win_rate'])} / 손익비 {payoff} / 평균 보유 {hold}일 / "
        f"거래당 비용 {tr['avg_cost_per_trade']}원 / 주문 {tr['orders']}"
    )
    print(
        f"소요 {elapsed:.2f}초 (데이터 {t_data - started:.2f} · 신호 {t_signal - t_data:.2f} · "
        f"엔진+기준선 {t_engine - t_signal:.2f} · 저장 {elapsed - (t_engine - started):.2f})"
    )
    if out:
        print(f"결과 저장: {out}")
    return 0


def cmd_kill(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    risk_guard.halt(store, args.reason or "수동 정지")
    print(f"비상 정지 ON — {store.risk['halt_reason']}")
    return 0


def cmd_resume(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    risk_guard.resume(store)
    print("비상 정지 해제 — 다음 사이클부터 주문합니다.")
    return 0


def cmd_reset(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    if not args.yes:
        answer = input(f"{s.db_path} 의 계정 '{s.user_id}' 장부를 초기화합니다. 계속할까요? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("취소했습니다.")
            return 1
    store.reset()
    print(f"초기화 완료 — 현금 {s.initial_capital:,.0f}원")
    return 0


def cmd_migrate_state(args) -> int:
    s = _settings_from_args(args)
    db_path = Path(args.db) if args.db else s.db_path
    try:
        summary = migrate_state_file(Path(args.path), db_path, force=args.force)
    except StoreError as exc:
        print(f"이전 실패: {exc}", file=sys.stderr)
        return 1
    print(f"{args.path} → {db_path} 이전 완료")
    for user_id, info in summary.items():
        print(
            f"  계정 {user_id}: 현금 {info['cash']:,.0f}원 / 보유 {info['positions']}종목 / "
            f"주문 {info['orders']}건 / 사이클 {info['cycles']}건 / 위험상태 {info['risk_keys']}키"
        )
    return 0


def cmd_config(args) -> int:
    s = _settings_from_args(args)
    print(json.dumps(s.to_dict(), ensure_ascii=False, indent=2))
    print(f"\n사용 가능한 전략: {', '.join(strategy.available()) or '없음'}")
    return 0


# ── 파서 ────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qts", description="qts 퀀트 트레이딩 시스템")
    parser.add_argument("-v", "--verbose", action="store_true", help="디버그 로그")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mode", choices=["paper", "live"], help="paper=가상장부만, live=브로커 주문까지")
    common.add_argument(
        "--broker",
        choices=["auto", "mock", "kis"],
        help="live 주문 브로커: mock=로그만, kis=KIS 모의(실전 차단), auto=키 있으면 kis",
    )
    common.add_argument("--source", dest="market_data_source", choices=["yahoo", "kis", "mock"], help="시세 소스")
    common.add_argument("--strategy", dest="strategy_id", help="strategies/<id>.json")
    common.add_argument("--symbols", nargs="+", help="대상 종목 직접 지정(manual)")
    common.add_argument("--top-n", dest="ai_top_n", type=int, help="점수 상위 N종목")
    common.add_argument("--budget", dest="per_trade_budget", type=float, help="1회 매수 예산(원)")
    common.add_argument("--buy-ratio", dest="buy_ratio", type=float)
    common.add_argument("--sell-ratio", dest="sell_ratio", type=float)
    common.add_argument("--aggressive", action="store_true", help="분봉 공격 모드")
    common.add_argument("--no-aggressive", action="store_true")
    common.add_argument("--user", dest="user_id", help="상태 파일 안의 계정 키")

    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("signals", parents=[common], help="지표·시그널만 출력(주문 없음)")
    p.set_defaults(func=cmd_signals)

    p = sub.add_parser("cycle", parents=[common], help="한 사이클 실행")
    p.add_argument("--dry-run", action="store_true", help="판단만 하고 장부를 바꾸지 않는다")
    p.add_argument("--json", action="store_true", help="사이클 로그 전체를 JSON 으로 출력")
    p.set_defaults(func=cmd_cycle)

    p = sub.add_parser("loop", parents=[common], help="주기 루프 실행")
    p.add_argument("--interval", dest="cycle_sec", type=int, help="사이클 주기(초)")
    p.add_argument("--max-cycles", type=int, help="N회 후 종료")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--market-hours", action="store_true", help="KRX 정규장(09:00~15:30 KST)에만 실행")
    p.set_defaults(func=cmd_loop)

    p = sub.add_parser("status", parents=[common], help="계좌·보유·위험관리 상태")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("orders", parents=[common], help="주문 기록")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_orders)

    p = sub.add_parser("backtest", parents=[common], help="포트폴리오 백테스트(엔진 v2, 다음 거래일 시가 체결)")
    p.add_argument("--spec", dest="strategy_id", help="strategies/<id>.json (미지정 시 기본 지표 점수)")
    p.add_argument("--start", required=True, help="시작일 YYYY-MM-DD")
    p.add_argument("--end", required=True, help="종료일 YYYY-MM-DD")
    p.add_argument("--no-save", action="store_true", help="runs/ 에 저장하지 않는다")
    p.add_argument("--runs-dir", help="결과 저장 위치(기본: 레포 루트 runs/)")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("kill", parents=[common], help="비상 정지")
    p.add_argument("reason", nargs="?", default="수동 정지")
    p.set_defaults(func=cmd_kill)

    p = sub.add_parser("resume", parents=[common], help="비상 정지 해제")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("reset", parents=[common], help="장부 초기화")
    p.add_argument("--yes", action="store_true", help="확인 없이 초기화")
    p.add_argument("--capital", dest="initial_capital", type=float, help="초기 자본(원)")
    p.set_defaults(func=cmd_reset)

    p = sub.add_parser("migrate-state", parents=[common], help="구 state.json → SQLite 일회성 이전")
    p.add_argument("path", help="local-py state.json 경로")
    p.add_argument("--db", help="대상 SQLite 경로(기본: 설정의 data/qts.db)")
    p.add_argument("--force", action="store_true", help="DB 에 같은 계정이 있으면 지우고 다시 옮긴다")
    p.set_defaults(func=cmd_migrate_state)

    p = sub.add_parser("config", parents=[common], help="현재 설정 확인")
    p.set_defaults(func=cmd_config)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
