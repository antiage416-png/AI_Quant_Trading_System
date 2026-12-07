# 출처: lumina-invest local-py/lumina_local/cli.py @ 3459717
# 변경: import 경로 변경, SQLite 저장소 사용, --broker / migrate-state 추가, backtest 를 엔진 v2 로 교체(M1).
#       M2: cycle/loop/signals 를 분해 사이클(qts.engine.cycle)로, strategy/validate 명령, --signal-mode,
#       공격 모드 옵션은 도움말에서 숨김.
"""qts CLI (`python -m qts.cli <명령>` 또는 설치 후 `qts <명령>`).

qts signals --strategy ma-cross-basic    # 판단만 본다(주문 없음)
qts cycle --dry-run                      # 한 사이클 판단 + 체결 시뮬(장부 변경 없음)
qts cycle --mode paper --broker mock     # 한 사이클 실행(내부 가상 장부 체결)
qts cycle --signal-mode custom           # 점수 임계값 + MA20 추세 필터
qts loop --market-hours                  # 주기 루프(장 시간에만)
qts status                               # 계좌·보유·위험관리 상태(SQLite)
qts orders --limit 20                    # 최근 주문
qts backtest --spec ma-cross-basic --start 2025-01-02 --end 2025-12-30
qts strategy list                        # drafts·approved 스펙 목록
qts strategy validate ma-cross-basic --start 2023-01-02 --end 2025-12-30   # 합격 시 approved 저장
qts validate ma-cross-basic ...          # 위와 같음(PRD F-C5 이름)
qts strategy scan                        # 전략 전체를 여러 구간에서 비교 → runs/…/scan.md (승인은 하지 않음)
qts strategy pine --all                  # Pine Script v6 내보내기(exports/pine/)
qts strategy retire ma-cross-basic 1
qts ml report ma-cross-basic             # 워크포워드 + ML off/rank/weight 비교 → runs/…/ml_compare.md
qts ml compare                           # Ridge vs LightGBM 표본 외 비교 → runs/…/model_compare.md
qts report --date 2026-12-07             # 일일 리포트(자산·체결·위험 지표·ML 근거)
qts ml train                             # 검증·채택 판정 → models/{model_id}/ (주 1회, --force)
qts ml final-eval <model_id>             # 최종 평가 구간(마지막 12개월) 열기 — events 에 기록
qts run-day --mode live --broker kis      # 하루 운영: 09:00 주문 → 체결 확인 반복 → 15:40 리포트(KIS 모의)
qts confirm --mode live                   # 열린 주문 체결 확인 1회(F-O5)
qts orders --status UNKNOWN LOST          # 주문 상태별 조회
qts kill --reason "사유" / resume --reason "사유"   # 비상 정지(미체결 전량 취소 요청) / 해제
qts preflight                             # 실전 사전 점검(하나라도 실패하면 실전 사이클 거부)
qts drift --from 2026-12-08 --to 2027-01-08   # 백테스트-모의 괴리 리포트
qts live readiness / status / enable / disable   # 실전 진입 조건·전환(enable 은 사용자가 직접)
qts orders-resolve <client_order_id> --reason "사유"   # LOST 주문을 증권사 기록으로 확인한 뒤 처리 완료로 표시
qts rebalance status / propose / approve <번호> / reject <번호> / step / history   # 코어 몫 리밸런싱(--mode live)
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
from .broker import orders as O
from .config import BASE_DIR, Settings
from .data.market_data import MarketData, is_krx_market_open
from .data.universe import QUANT_STOCKS, STOCK_MAP
from .engine import cycle as cycle_mod
from .engine.auto_trade import AutoTrader, summarize
from .report.notify import build_notifier
from .risk import risk_guard
from .store import Store, StoreError, migrate_state_file, queries


def _settings_from_args(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    overrides: dict = {}
    for name in ("mode", "broker", "market_data_source", "strategy_id", "symbol_source", "user_id", "signal_mode"):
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


def _runner(args: argparse.Namespace):
    """분해 사이클(기본). 공격 모드(숨김 옵션)만 M0 AutoTrader 로 돈다(PRD D9: 1차 제외, 코드 보존)."""
    s = _settings_from_args(args)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    if s.aggressive and s.mode == "live":
        # M0 공격 모드는 가상 체결 뒤 실주문을 내는 구 경로(결함 #4)라 주문 계층(M4)을 거치지 않는다 → live 금지
        raise SystemExit("공격 모드는 live 에서 쓸 수 없습니다(PRD D9 1차 제외, 주문 계층 미적용).")
    if s.aggressive:
        logging.getLogger(__name__).warning("공격 모드는 1차 범위 밖입니다(PRD D9) — M0 사이클로 실행합니다.")
        return AutoTrader(s)
    return cycle_mod.Cycle(s)


# ── 명령 ────────────────────────────────────────────────────────────────
def cmd_signals(args) -> int:
    s = _settings_from_args(args)
    if s.aggressive:
        print("공격 모드 시그널 보기는 지원하지 않습니다(PRD D9).", file=sys.stderr)
        return 2
    runner = cycle_mod.Cycle(s)
    ctx = cycle_mod.CycleContext(runner.settings, runner.store, runner.market, None, True, runner.signal_mode)
    st = cycle_mod.load_state(ctx)
    snap = cycle_mod.collect_data(ctx)
    cand = cycle_mod.build_candidates(ctx, st, snap)
    scores = cycle_mod.score(ctx, st, snap, cand)
    log = cand.strategy_log
    print(
        f"시세={s.market_data_source} signal_mode={runner.signal_mode} "
        f"전략={log.get('id') or '-'} v{log.get('version')} 적용={log.get('applied')} / 판단 종목={len(scores.items)}개"
    )
    if log.get("error"):
        print(f"  ! {log['error']}")
    if cand.note:
        print(f"  ! {cand.note}")
    print(f"{'점수':>9} {'종목':<22}{'현재가':>12} {'판단':<8} 근거")
    items = sorted(scores.items, key=lambda i: (i.score is None, -(i.score or 0)))
    for i in items:
        sc = "-" if i.score is None else f"{i.score:+.3f}" if isinstance(i.score, float) else f"{i.score:+d}"
        print(f"{sc:>9} {i.symbol} {i.name:<10}{i.price:>12,.0f} {i.action:<8} {' | '.join(i.reasons)[:80]}")
    for e in snap.errors:
        print(f"{'-':>9} {e['symbol']} {e['name']:<10}{'-':>12} 판단 불가  {e['error'][:60]}")
    return 0


def cmd_cycle(args) -> int:
    trader = _runner(args)
    cycle = trader.run_cycle(dry_run=args.dry_run)
    if args.json:
        print(json.dumps(cycle, ensure_ascii=False, indent=2))
    else:
        summarize(cycle)
        for row in cycle.get("risk", {}).get("skipped") or []:
            print(f"    [생략] {row['side']} {row['symbol']} — {row.get('detail') or row['reason']}")
    return 0


def cmd_loop(args) -> int:
    trader = _runner(args)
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
    if s.mode == "live":
        _print_live_status(s, store)
    return 0


def _print_live_status(s: Settings, store: Store) -> None:
    """live: 브로커 잔고(진실 원천) + 봇 소유 범위 + 열린 주문 + 장부↔잔고 대조."""
    print(f"\n[live {s.run_mode}] 위 [계좌]는 paper 가상 장부입니다. live 는 브로커 잔고가 기준입니다.")
    try:
        mgr = _order_manager(s, store)
        acct = mgr.account()
    except Exception as exc:  # noqa: BLE001
        print(f"  잔고 조회 실패: {exc}")
        return
    print(f"  현금 {acct.cash:,.0f} / 보유평가 {acct.holdings_value:,.0f} / 총평가 {acct.total_eval:,.0f}")
    for label, origin in (("봇", "auto"), ("코어", "rebalance")):
        for sym, p in mgr.bot_positions(acct, origin).items():
            print(
                f"  {label} 보유 {sym} {p['name']:<10} {p['quantity']:>5d}주 "
                f"({label} 기록 {p['bot_qty']} / 잔고 {p['broker_qty']})"
            )
    rec = mgr.reconcile(acct)
    print(
        f"  장부↔잔고 불일치 {rec['mismatch_count']}건 {rec['mismatch'] or ''} / 봇 범위 밖 보유 {rec['outside_bot'] or '없음'}"
    )
    rs = queries.risk_status(store)
    print(
        f"  열린 주문 {rs['open_orders']}건 / 오늘 LOST {rs['lost_today']}건 / 자동매매 {'ON' if rs['auto_enabled'] else 'OFF'}"
    )


def cmd_orders(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    status = args.status or (list(O.OPEN) if args.open else None)
    rows = queries.orders(store, status=status, symbol=args.symbol, limit=args.limit)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("주문 기록이 없습니다.")
        return 0
    for o in reversed(rows):
        px = o["limit_price"] if o["limit_price"] is not None else o["avg_fill_price"] or 0
        fill = f"{o['filled_qty']}/{o['qty']}"
        slip = "" if o["slippage_pct"] is None else f" 슬리피지 {o['slippage_pct']:+.3f}%"
        print(
            f"{o['created_at'][:19]} {o['environment']:<9} {o['status']:<16} {o['side']:<4} {o['symbol']:>10} "
            f"{o['name']:<10} {fill:>9}주 @{px:>10,.0f} {o['fill_source'] or '':<8} "
            f"{o['client_order_id'] or '':<25}{slip}  {(o['message'] or o['reason'])[:60]}"
        )
    return 0


def _order_manager(s: Settings, store: Store):
    """live 설정의 브로커로 OrderManager 를 만든다(paper 면 None)."""
    from .broker import build_broker
    from .broker.settings import OrderConfig
    from .engine.execution import OrderManager

    if s.mode != "live":
        return None
    broker = build_broker(s)
    return OrderManager(store, broker, OrderConfig.load(s.orders_config_path), notifier=build_notifier(s, store))


def cmd_confirm(args) -> int:
    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    mgr = _order_manager(s, store)
    if mgr is None:
        print("confirm 은 live 모드에서만 의미가 있습니다(--mode live). paper 는 가상 장부에서 즉시 체결됩니다.")
        return 2
    summary = mgr.confirm()
    print(json.dumps(summary, ensure_ascii=False, indent=2) if args.json else _confirm_line(summary))
    return 0 if not summary["errors"] else 1


def _confirm_line(sm: dict) -> str:
    return (
        f"체결 확인: 확인 {sm['checked']} / 갱신 {sm['updated']} / 체결 {sm['filled']} / 복구 {sm['recovered']} / "
        f"추정 {sm['inferred']} / 취소요청 {sm['cancel_requested']} / 소멸 {sm['expired']} / 모호 {sm['ambiguous']} / "
        f"LOST {sm['lost']} / 이월 {sm['deferred']}" + (f"\n  오류: {sm['errors']}" if sm["errors"] else "")
    )


def cmd_run_day(args) -> int:
    from .engine.run_day import RunDay

    s = _settings_from_args(args)
    if s.mode != "live":
        print("run-day 는 --mode live 에서 돈다(브로커: kis = KIS 모의, mock = 키 없이 리허설).", file=sys.stderr)
        return 2
    if args.ignore_market_hours:
        if s.broker != "mock":
            print("--ignore-market-hours 는 --broker mock 리허설에서만 쓸 수 있습니다.", file=sys.stderr)
            return 2
        s = replace(s, kis_enforce_market_hours=False)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    runner = RunDay(cycle_mod.Cycle(s), wait=not args.no_wait)
    result = runner.run()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result["status"] in ("ok", "skipped") else 1


def cmd_report(args) -> int:
    """일일 리포트 → <데이터 폴더>/reports/YYYY-MM-DD.md"""
    from datetime import UTC, date, datetime

    from .report import daily

    s = _settings_from_args(args)
    day = args.date or O.kst_date(datetime.now(UTC))
    try:
        date.fromisoformat(day)
    except ValueError:
        print(f"--date 는 YYYY-MM-DD 형식이어야 합니다: {day}", file=sys.stderr)
        return 2
    store = Store(s.db_path, s.user_id, s.initial_capital)
    try:
        if daily.update_snapshot_risk(store, MarketData(s, build_market_client(s)), day, s) is None:
            print(f"  ! {day} 계좌 스냅샷이 없습니다(그날 사이클을 돌리지 않음) — 위험 지표 없이 만듭니다.")
        out_dir = Path(args.out_dir) if args.out_dir else s.data_dir / "reports"
        path, report = daily.write_report(store, day, out_dir)
        print(daily.render(report))
        print(f"저장: {path}")
        if args.send:
            notifier = build_notifier(s, store)
            if not notifier.channels:
                print("텔레그램 설정(TELEGRAM_BOT_TOKEN·TELEGRAM_CHAT_ID)이 없어 보내지 않았습니다.")
            notifier.notice("daily_summary", daily.summary_text(report))
    finally:
        store.close()
    return 0


def _spec_symbols(spec: dict | None, explicit: list[str] | None) -> list[str]:
    """대상 종목: --symbols > 스펙 universe(6자리 코드) > 유니버스 전체(30종목)."""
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
    from .backtest.data import load_inputs, signals_for, warmup_days_for
    from .backtest.engine import BacktestParams, DataMissingError
    from .backtest.engine import run_backtest as run_v2
    from .backtest.runs import save_run
    from .strategy.signal import build_spec_signals
    from .strategy.spec import SpecError, resolve

    s = _settings_from_args(args)
    spec, dsl_spec = None, None
    if s.strategy_id:
        try:
            dsl_spec = resolve(s.strategy_id)
        except SpecError as exc:
            spec = strategy.load(s.strategy_id)  # (구) local-py 스펙
            if spec is None:
                print(f"전략 스펙을 찾을 수 없습니다: {exc}", file=sys.stderr)
                return 2
    if dsl_spec is not None:
        spec = dsl_spec.to_dict()
        symbols = [x for x in dsl_spec.universe if not args.symbols or x in args.symbols]
    else:
        symbols = _spec_symbols(spec, args.symbols)
    costs = load_costs(s.costs_path)
    params = BacktestParams.from_settings(s, spec)
    started = time.perf_counter()
    try:
        warm = warmup_days_for(dsl_spec.lookback_bars()) if dsl_spec is not None else None
        panel, calendar, notes = load_inputs(s, symbols, args.start, args.end, warmup_days=warm)
        t_data = time.perf_counter()
        if dsl_spec is not None:
            state, score = build_spec_signals(panel, dsl_spec, strict=s.spec_universe_strict)
        else:
            state, score = signals_for(panel, spec)
        t_signal = time.perf_counter()
        result = run_v2(state, panel, spec, costs, args.start, args.end, params=params, calendar=calendar, scores=score)
    except (DataMissingError, ValueError) as exc:
        print(f"백테스트 중단: {exc}", file=sys.stderr)
        return 1
    t_engine = time.perf_counter()
    if dsl_spec is not None:
        notes = [*notes, f"스펙 {dsl_spec.label()} checksum={dsl_spec.compute_checksum()}"]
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
    """F-C4: kill switch + 자동매매 OFF + (live) 미체결 전량 취소 요청 + 알림 + events."""
    from .engine.halt import emergency_halt

    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    reason = args.reason_opt or args.reason or "수동 정지"
    mgr = None
    try:
        mgr = _order_manager(s, store)
    except Exception as exc:  # 브로커를 못 만들어도 정지는 한다
        print(f"  ! 브로커 준비 실패 — 미체결 취소 요청 없이 정지만 합니다: {exc}")
    notifier = mgr.notifier if mgr is not None else build_notifier(s, store)
    summary = emergency_halt(store, mgr, reason, source="cli", notifier=notifier)
    c = summary.get("cancel") or {}
    print(
        f"비상 정지 ON — {reason} / 미체결 취소 요청 {c.get('requested', 0)}건, 실패 {c.get('failed', 0)}건, "
        f"주문번호 미확인 {c.get('unresolved', 0)}건"
    )
    for e in summary["errors"]:
        print(f"  ! {e}")
    return 0


def cmd_resume(args) -> int:
    from .engine.halt import resume

    s = _settings_from_args(args)
    store = Store(s.db_path, s.user_id, s.initial_capital)
    reason = args.reason_opt or args.reason
    if not reason:
        print('해제 사유가 필요합니다: qts resume --reason "사유"', file=sys.stderr)
        return 2
    resume(store, reason)
    print(f"비상 정지 해제 — {reason} / 다음 사이클부터 주문합니다.")
    return 0


def cmd_preflight(args) -> int:
    from .live.preflight import run_preflight, table

    s = _settings_from_args(args)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    with Store(s.db_path, s.user_id, s.initial_capital) as store:
        checks = run_preflight(s, store)
    ok = all(c.ok for c in checks)
    print(table(checks))
    print(f"\n사전 점검: {'통과' if ok else '실패 — 실전 사이클은 주문하지 않습니다'}")
    return 0 if ok else 1


def cmd_drift(args) -> int:
    from .live.drift import build_drift, to_markdown, write_drift
    from .strategy.spec import SpecError, latest_approved

    s = _settings_from_args(args)
    try:
        spec = latest_approved(s.strategy_id) if s.strategy_id else None
        if spec is None:
            print("approved 스펙이 필요합니다: --strategy <id> 또는 QUANT_STRATEGY_ID", file=sys.stderr)
            return 2
        with Store(s.db_path, s.user_id, s.initial_capital) as store:
            d = build_drift(store, spec, s, args.start, args.end, environment=args.env)
            path = write_drift(store, d, Path(args.out_dir) if args.out_dir else s.data_dir / "reports")
    except (SpecError, ValueError) as exc:
        print(f"괴리 리포트 실패: {exc}", file=sys.stderr)
        return 1
    print(to_markdown(d))
    print(f"저장: {path}")
    return 0


def cmd_live(args) -> int:
    from .broker.real_guard import REAL_TRADING_UNLOCKED
    from .live import activation, readiness
    from .live.limits import LiveConfigError, load_limits, sync_limits

    s = _settings_from_args(args)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    with Store(s.db_path, s.user_id, s.initial_capital) as store:
        if args.live_command == "disable":
            was = activation.disable(store)
            print("실전 OFF" + ("" if was else " (원래 꺼져 있었음)") + " — 새 주문을 내지 않습니다.")
            print("이미 낸 미체결 주문까지 취소하려면: qts kill --reason 사유")
            return 0
        try:
            conds = readiness.evaluate(store)
            if args.live_command == "readiness":
                print(readiness.to_markdown(conds))
                return 0 if readiness.passed(conds) else 1
            limits = load_limits()
            sync_limits(store, limits)
        except (LiveConfigError, KeyError, ValueError) as exc:
            print(f"실전 설정 오류: {exc}", file=sys.stderr)
            return 1
        if args.live_command == "status":
            why = activation.inactive_reason(s, store)
            print(f"실전 주문: {'꺼짐 — ' + why if why else '켜짐'}")
            print(f"빌드 잠금: {'풀림' if REAL_TRADING_UNLOCKED else '잠김(docs/runbook.md 실전 전환 절차)'}")
            print(f"진입 조건: {'통과' if readiness.passed(conds) else '미통과 — qts live readiness'}")
            print(f"한도: {limits}")
            return 0
        print(f"실전 한도: {limits}")
        try:
            last4 = input("실전 계좌번호 8자리의 끝 4자리를 입력하세요: ")
        except EOFError:
            last4 = ""
        failed = activation.enable(s, store, last4, ready=readiness.passed(conds))
    if failed:
        print("실전 전환 실패:", file=sys.stderr)
        for f in failed:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("실전 ON — 다음 사이클부터 실제 주문이 나갑니다. 끄기: qts live disable")
    if not REAL_TRADING_UNLOCKED:
        print("단, 코드의 빌드 잠금이 아직 걸려 있어 실전 주문은 나가지 않습니다(docs/runbook.md).")
    return 0


def cmd_rebalance(args) -> int:
    from .broker import BrokerError
    from .rebalance.service import RebalanceError, Rebalancer, max_drift

    s = _settings_from_args(args)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    if args.rebalance_command == "history":
        with Store(s.db_path, s.user_id, s.initial_capital) as store:
            print(json.dumps(queries.rebalance_history(store, args.limit), ensure_ascii=False, indent=2))
        return 0
    try:
        reb = Rebalancer(cycle_mod.Cycle(s))
        if args.rebalance_command == "status":
            targets, snap = reb.targets(), reb.snapshot()
            print(
                f"[{reb.env}] 코어 원금 {snap.sleeve.capital:,.0f} / 자산 {snap.nav:,.0f} / 현금 {snap.sleeve.cash:,.0f} "
                f"/ 방식 {reb.cfg.method} / 최대 이탈 {max_drift(snap, targets):.2f}%p"
            )
            for sym in sorted({*targets, *snap.held}):
                print(
                    f"  {sym:<10} {snap.held.get(sym, 0):>5d}주 현재 {snap.weight(sym):6.2f}% 목표 {targets.get(sym, 0):6.2f}%"
                )
            run = reb.active() or reb.pending()
            print(f"  #{run['id']} {run['status']}" if run else "  진행 중인 제안 없음")
            return 0
        if args.rebalance_command == "propose":
            out = reb.propose()
        elif args.rebalance_command == "approve":
            out = reb.approve(args.run_id)
        elif args.rebalance_command == "reject":
            out = reb.reject(args.run_id)
        else:
            print(_confirm_line(reb.orders.confirm()))
            out = reb.advance() or {"status": "진행 중인 리밸런스 없음"}
    except (RebalanceError, BrokerError, ValueError) as exc:
        print(f"리밸런싱: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_orders_resolve(args) -> int:
    """LOST 주문을 사람이 증권사 기록에서 확인했다고 표시한다. 상태·수량은 바꾸지 않는다."""
    s = _settings_from_args(args)
    reason = args.reason.strip()
    if not reason:
        print("확인 내용(--reason)이 필요합니다.", file=sys.stderr)
        return 2
    with Store(s.db_path, s.user_id, s.initial_capital) as store:
        found = O.OrderBook(store, "").by_coid(args.client_order_id)
        if found is None or found.status != O.LOST:
            print("LOST 상태인 주문이 아닙니다.", file=sys.stderr)
            return 1
        O.OrderBook(store, found.environment).touch(found, extra={"resolved": reason[:300]})
        store.log_event("order_resolved", {"coid": found.client_order_id, "reason": reason[:300]})
    print(f"처리 완료 표시: {args.client_order_id}")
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
    from .strategy.spec import list_specs

    rows = list_specs()
    print(f"\n전략 스펙: {', '.join(sorted({r['id'] for r in rows})) or '없음'}")
    print(f"(구) local-py 스펙: {', '.join(strategy.available()) or '없음'}")
    return 0


# ── 전략 스펙 (M2) ───────────────────────────────────────────────────────
PINE_DIR = BASE_DIR / "exports" / "pine"


def _resolve_spec(ref: str):
    from .strategy.spec import SpecError, resolve

    try:
        return resolve(ref)
    except SpecError as exc:
        print(f"스펙 오류: {exc}", file=sys.stderr)
        return None


def cmd_strategy_list(args) -> int:
    from .strategy.spec import SpecError, list_specs

    try:
        rows = list_specs()
    except SpecError as exc:
        print(f"스펙 오류: {exc}", file=sys.stderr)
        return 1
    print(f"{'id':<24}{'버전':>5}  {'상태':<9}경로")
    for r in rows:
        v = "-" if r["version"] is None else f"v{r['version']}"
        print(f"{r['id']:<24}{v:>5}  {r['status']:<9}{Path(r['path']).relative_to(BASE_DIR)}")
    legacy = strategy.available()
    if legacy:
        print(f"\n(구) local-py 스펙 strategies/legacy/: {', '.join(legacy)} — M0 대조용")
    return 0


def cmd_strategy_show(args) -> int:
    spec = _resolve_spec(args.spec)
    if spec is None:
        return 2
    print(json.dumps(spec.model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(f"\n계산 checksum={spec.compute_checksum()}")
    return 0


def cmd_strategy_validate(args) -> int:
    from .backtest.engine import DataMissingError
    from .strategy.spec import SpecError
    from .strategy.validate import validate_spec

    s = _settings_from_args(args)
    spec = _resolve_spec(args.spec)
    if spec is None:
        return 2
    try:
        rep = validate_spec(
            spec,
            s,
            args.start,
            args.end,
            runs_root=Path(args.runs_dir) if args.runs_dir else None,
            save_run_files=not args.no_save,
            save_spec=not args.dry_run,
        )
    except (DataMissingError, SpecError, ValueError) as exc:
        print(f"검증 중단: {exc}", file=sys.stderr)
        return 1
    if args.json:
        out = {
            "spec": spec.id,
            "checksum": spec.compute_checksum(),
            "verdict": rep.verdict.to_dict(),
            "run_dir": str(rep.run_dir) if rep.run_dir else None,
            "saved": str(rep.saved_path) if rep.saved_path else None,
            "warnings": rep.result.warnings,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if rep.verdict.passed else 3
    m = rep.result.metrics
    print(
        f"[{spec.label()}] {rep.result.start} ~ {rep.result.end} {len(rep.result.symbols)}종목 / "
        f"시세={s.market_data_source} / checksum={spec.compute_checksum()}"
    )
    for w in rep.result.warnings:
        print(f"  ! {w}")
    print(f"{'기준':<20}{'값':>16}{'기준값':>16}  판정")
    for c in rep.verdict.checks:
        print(f"{c['name']:<20}{_fmt(c['value']):>16}{_fmt(c['threshold']):>16}  {'통과' if c['ok'] else '불합격'}")
    eq = m["equity"]
    print(
        f"최종자산 {float(m['final_equity']):,.0f} / CAGR {_pct(eq['cagr'])} / MDD {_pct(eq['mdd'])} / "
        f"거래 {m['trades']['trades']}회 / B&H {float(m['baseline_buy_and_hold']['final_equity']):,.0f}"
    )
    print(f"판정: {'합격' if rep.verdict.passed else '불합격'}")
    if rep.run_dir:
        print(f"백테스트 기록: {rep.run_dir}")
    if rep.saved_path:
        print(
            f"approved 저장: {rep.saved_path.relative_to(BASE_DIR) if rep.saved_path.is_relative_to(BASE_DIR) else rep.saved_path}"
        )
    elif rep.verdict.passed and args.dry_run:
        print("--dry-run: approved 버전을 저장하지 않았습니다.")
    return 0 if rep.verdict.passed else 3


def cmd_strategy_scan(args) -> int:
    from datetime import datetime

    from .strategy import scan
    from .strategy.spec import SpecError, draft_path, list_specs, load_spec

    if bool(args.start) != bool(args.end):
        print("--start 와 --end 는 함께 주세요.", file=sys.stderr)
        return 2
    s = _settings_from_args(args)
    try:
        ids = list(dict.fromkeys(args.ids)) or [r["id"] for r in list_specs() if r["status"] == "draft"]
        specs = [load_spec(draft_path(i)) for i in ids]
        periods = [{"name": "지정", "start": args.start, "end": args.end}] if args.start else scan.load_periods()
        scans = [scan.scan_period(specs, s, p) for p in periods]
    except (SpecError, ValueError) as exc:
        print(f"비교 중단: {exc}", file=sys.stderr)
        return 1
    data, md = scan.to_dict(scans), scan.to_markdown(specs, scans, float(s.per_trade_budget))
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else md)
    if not args.no_save:
        root = Path(args.runs_dir) if args.runs_dir else BASE_DIR / "runs"
        out = root / f"{datetime.now():%Y%m%d-%H%M%S}-strategy-scan"
        out.mkdir(parents=True)
        (out / "scan.md").write_text(md, encoding="utf-8")
        (out / "scan.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"비교 저장: {out}", file=sys.stderr)
    return 0


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:,.0f}" if abs(f) >= 1000 else f"{f:g}"


def cmd_strategy_pine(args) -> int:
    from .features.formula import FormulaError, to_pine
    from .strategy.spec import list_specs, load_spec

    if args.all:
        specs = [load_spec(r["path"]) for r in list_specs() if r["status"] == "draft"]
    elif args.spec:
        spec = _resolve_spec(args.spec)
        if spec is None:
            return 2
        specs = [spec]
    else:
        print("스펙 이름을 주거나 --all 을 쓰세요.", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else PINE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for spec in specs:
        try:
            code = to_pine(
                spec.name or spec.id,
                spec.indicator,
                spec.entry,
                spec.exit,
                spec.params,
                header=[f"spec {spec.label()} checksum={spec.compute_checksum()}"],
            )
        except FormulaError as exc:
            print(f"{spec.id}: Pine 변환 불가 — {exc}", file=sys.stderr)
            rc = 1
            continue
        path = out_dir / f"{spec.id}.pine"
        path.write_text(code, encoding="utf-8")
        print(f"{path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path}")
    return rc


def cmd_strategy_retire(args) -> int:
    from .strategy.spec import SpecError, retire

    try:
        path = retire(args.id, args.version)
    except SpecError as exc:
        print(f"스펙 오류: {exc}", file=sys.stderr)
        return 1
    print(f"retired: {path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path}")
    return 0


def _add_validate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("spec", help="스펙 id(drafts/<id>.json 또는 최신 approved), id@v3, 또는 JSON 경로")
    p.add_argument("--start", required=True, help="시작일 YYYY-MM-DD")
    p.add_argument("--end", required=True, help="종료일 YYYY-MM-DD")
    p.add_argument("--dry-run", action="store_true", help="합격해도 approved 버전을 저장하지 않는다")
    p.add_argument("--no-save", action="store_true", help="runs/ 에 백테스트 기록을 남기지 않는다")
    p.add_argument("--runs-dir", help="백테스트 기록 위치(기본: 레포 루트 runs/)")
    p.add_argument("--json", action="store_true", help="판정 결과를 JSON 으로 출력")
    p.set_defaults(func=cmd_strategy_validate)


# ── ML (M3) ─────────────────────────────────────────────────────────────
def _ml_config(args):
    from .ml.pipeline import MlConfig

    return MlConfig.load(Path(args.ml_config) if getattr(args, "ml_config", None) else None)


def _ml_print_eval(ev, out_dir) -> None:
    ic, q = ev.ev["ic"], ev.ev["quantile"]
    for n in ev.notes:
        print(f"  ! {n}")
    print(
        f"표본 외 IC 평균 {ic['ic_mean']} / 양수 비율 {ic['ic_positive_ratio']} / t {ic['t_stat']} "
        f"(겹침 없음 t {ic['t_stat_nonoverlap']}) / {ic['days']}일"
    )
    print(f"상위−하위 분위 {ev.cfg.horizon}일 수익 차이 평균 {q['spread_mean']}")
    if ev.compare is not None:
        print(f"비교 백테스트 {ev.compare.start} ~ {ev.compare.end} {len(ev.compare.symbols)}종목")
        print(f"{'':<14}{'최종자산':>14}{'CAGR':>9}{'MDD':>9}{'샤프':>8}{'거래':>6}")
        for k, m in ev.compare.metrics().items():
            sharpe = "-" if m["sharpe"] is None else f"{m['sharpe']:.2f}"
            print(
                f"{k:<14}{float(m['final_equity']):>14,.0f}{_pct(m['cagr']):>9}{_pct(m['mdd']):>9}{sharpe:>8}"
                f"{m['trades'] if m['trades'] is not None else '-':>6}"
            )
    for c in ev.verdict["checks"]:
        print(f"  {c['name']:<22}{_fmt(c['value']):>12}  {c['threshold']:<20} {'통과' if c['ok'] else '불합격'}")
    print(f"채택 판정: {'채택' if ev.verdict['adopted'] else '불채택(규칙만으로 운영)'}")
    if out_dir:
        print(f"리포트: {out_dir / 'ml_compare.md'}")


def cmd_ml_report(args) -> int:
    from .backtest.engine import DataMissingError
    from .ml.pipeline import run_evaluation, write_report
    from .strategy.spec import SpecError

    s = _settings_from_args(args)
    spec = _resolve_spec(args.spec)
    if spec is None:
        return 2
    try:
        cfg = _ml_config(args)
        if args.model:
            cfg = replace(cfg, model_type=args.model)
        ev = run_evaluation(s, cfg, spec, cache_hours=args.cache_hours)
    except (DataMissingError, SpecError, ValueError) as exc:
        print(f"ML 리포트 중단: {exc}", file=sys.stderr)
        return 1
    out = write_report(ev, s, Path(args.runs_dir) if args.runs_dir else None)
    print(f"[ml report] {spec.label()} / 시세={s.market_data_source}")
    _ml_print_eval(ev, out)
    return 0


def cmd_ml_compare(args) -> int:
    """Ridge vs LightGBM 표본 외 비교(모델을 저장하지 않는다)."""
    from .backtest.engine import DataMissingError
    from .ml.pipeline import choose_model, compare_models, write_model_comparison

    s = _settings_from_args(args)
    cfg = _ml_config(args)
    spec = _resolve_spec(args.spec or cfg.adoption_spec)
    if spec is None:
        return 2
    try:
        evs = compare_models(s, cfg, spec, cache_hours=args.cache_hours)
    except (DataMissingError, ValueError) as exc:
        print(f"모델 비교 중단: {exc}", file=sys.stderr)
        return 1
    out = write_model_comparison(evs, s, Path(args.runs_dir) if args.runs_dir else None)
    for t, ev in evs.items():
        print(f"── {t}")
        _ml_print_eval(ev, None)
    print(f"채택 모델: {choose_model(evs)[0] or '없음(규칙만으로 운영)'}\n리포트: {out / 'model_compare.md'}")
    return 0


def cmd_ml_train(args) -> int:
    from datetime import UTC, datetime

    from .backtest.engine import DataMissingError
    from .ml import registry
    from .ml.models import MODEL_TYPES
    from .ml.pipeline import choose_model, compare_models, train_and_register, write_model_comparison, write_report
    from .strategy.spec import SpecError

    s = _settings_from_args(args)
    cfg = _ml_config(args)
    types = MODEL_TYPES if args.model == "auto" else (args.model,)
    last = registry.latest(Path(args.models_dir) if args.models_dir else None)
    if last and not args.force:
        age = datetime.now(UTC) - datetime.fromisoformat(last["created_at"])
        if age.days < cfg.retrain_days:
            print(
                f"최근 모델 {last['model_id']} 이 {age.days}일 전에 학습됨(주기 {cfg.retrain_days}일) — 건너뜀. --force 로 강제."
            )
            return 0
    spec = _resolve_spec(args.spec or cfg.adoption_spec)
    if spec is None:
        return 2
    try:
        evs = compare_models(s, cfg, spec, types, cache_hours=args.cache_hours)
    except (DataMissingError, SpecError, ValueError) as exc:
        print(f"ML 학습 중단: {exc}", file=sys.stderr)
        return 1
    winner, best = choose_model(evs)
    ev = evs[winner or best]  # 통과한 모델이 없으면 IC 가 높은 쪽을 adopted=False 로 기록만 한다
    if len(evs) > 1:
        cmp_dir = write_model_comparison(evs, s, Path(args.runs_dir) if args.runs_dir else None)
        print(f"모델 비교: {cmp_dir / 'model_compare.md'} / 채택 {winner or '없음'} / 등록 {winner or best}")
    model_id = args.model_id or registry.new_model_id(winner or best)
    out = write_report(ev, s, Path(args.runs_dir) if args.runs_dir else None, model_id=model_id)
    model_id, path, meta = train_and_register(
        ev, s, model_id=model_id, models_root=Path(args.models_dir) if args.models_dir else None, report_dir=out
    )
    print(
        f"[ml train] {model_id} / 판정 스펙 {spec.label()} / 시세={s.market_data_source} / 종목 {len(meta['universe'])}"
    )
    _ml_print_eval(ev, out)
    print(
        f"모델 저장: {path} (학습 {meta['trained_from']} ~ {meta['trained_until']}, 라벨 끝 {meta['label_until']}, "
        f"adopted={meta['adopted']})"
    )
    return 0


def cmd_ml_final_eval(args) -> int:
    from datetime import UTC, datetime

    from .ml import registry
    from .ml.pipeline import final_evaluation

    s = _settings_from_args(args)
    cfg = _ml_config(args)
    root = Path(args.models_dir) if args.models_dir else None
    try:
        prev = registry.final_eval_count(args.model_id, root)
        registry.load_meta(args.model_id, root)
    except registry.ModelError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if prev and not args.again:
        print(
            f"{args.model_id} 의 최종 평가 구간은 이미 {prev}번 열렸습니다(1회 원칙). 그래도 열려면 --again.",
            file=sys.stderr,
        )
        return 3
    store = Store(s.db_path, s.user_id, s.initial_capital)
    try:
        # 열람은 결과와 상관없이 먼저 기록한다(중간에 실패해도 '열었다'는 사실은 남는다).
        store.log_event("ml_final_eval_open", {"model_id": args.model_id, "previous_opens": prev})
        result = final_evaluation(s, cfg, args.model_id, models_root=root, cache_hours=args.cache_hours)
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **result}
        count = registry.append_final_eval(args.model_id, record, root)
        store.log_event(
            "ml_final_eval",
            {"model_id": args.model_id, "open_count": count, "ic": result["ic"], "period": result["period"]},
        )
    except (ValueError, registry.ModelError) as exc:
        store.log_event("ml_final_eval_failed", {"model_id": args.model_id, "error": str(exc)[:300]})
        print(f"최종 평가 중단: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    ic, q = result["ic"], result["quantile"]
    print(
        f"[ml final-eval] {args.model_id} {result['period']['start']} ~ {result['period']['end']} (자료 끝 {result['data_end']})"
    )
    print(
        f"IC 평균 {ic['ic_mean']} / 양수 비율 {ic['ic_positive_ratio']} / t {ic['t_stat']} "
        f"(겹침 없음 t {ic['t_stat_nonoverlap']}) / {ic['days']}일 / 분위 차이 {q['spread_mean']}"
    )
    print(f"열람 {count}회째 — events 표와 models/{args.model_id}/final_eval.jsonl 에 기록했습니다.")
    return 0


def cmd_ml_list(args) -> int:
    from .ml import registry

    models = registry.list_models(Path(args.models_dir) if args.models_dir else None)
    if not models:
        print("모델 없음 (models/)")
        return 0
    for m in models:
        ic = (m.get("validation") or {}).get("ic") or {}
        print(
            f"{m['model_id']:<28} adopted={str(m.get('adopted')):<5} 학습~{m.get('trained_until')} "
            f"IC {ic.get('ic_mean')} / {ic.get('ic_positive_ratio')}  ({m.get('created_at')})"
        )
    return 0


def _add_ml_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ml-config", help="ML 설정 파일(기본 config/ml.json)")
    p.add_argument("--runs-dir", help="리포트 위치(기본: 레포 루트 runs/)")
    p.add_argument("--models-dir", help="모델 레지스트리 위치(기본: 레포 루트 models/)")
    p.add_argument(
        "--cache-hours", type=float, help="시세 캐시 허용 나이(시간). 크게 주면 로컬 캐시만 사용(기본: 설정값)"
    )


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
    common.add_argument("--strategy", dest="strategy_id", help="전략 스펙 id (strategies/<id>/v<n>.json 최신 approved)")
    common.add_argument(
        "--signal-mode",
        dest="signal_mode",
        choices=["spec", "custom"],
        help="spec=approved 스펙(기본) / custom=점수+MA20",
    )
    common.add_argument("--symbols", nargs="+", help="대상 종목 직접 지정(manual)")
    common.add_argument("--top-n", dest="ai_top_n", type=int, help="점수 상위 N종목")
    common.add_argument("--budget", dest="per_trade_budget", type=float, help="1회 매수 예산(원)")
    common.add_argument("--buy-ratio", dest="buy_ratio", type=float)
    common.add_argument("--sell-ratio", dest="sell_ratio", type=float)
    # 공격 모드: PRD D9·F-C1 1차 제외. 코드는 남기되 도움말에서 숨긴다.
    common.add_argument("--aggressive", action="store_true", help=argparse.SUPPRESS)
    common.add_argument("--no-aggressive", action="store_true", help=argparse.SUPPRESS)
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

    p = sub.add_parser("orders", parents=[common], help="주문 기록(상태 기계)")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--status", nargs="+", choices=[*O.STATUSES, "SKIPPED"], help="상태로 거르기")
    p.add_argument(
        "--open", action="store_true", help="열린 주문만(PENDING·ACCEPTED·PARTIALLY_FILLED·CANCEL_REQUESTED·UNKNOWN)"
    )
    p.add_argument("--symbol", help="종목")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_orders)

    p = sub.add_parser("confirm", parents=[common], help="열린 주문 체결 확인 1회(live)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_confirm)

    p = sub.add_parser("run-day", parents=[common], help="하루 운영(live): 09:00 주문 → 체결 확인 → 15:40 리포트")
    p.add_argument("--no-wait", action="store_true", help="시각을 기다리지 않고 바로 실행(점검용)")
    p.add_argument("--ignore-market-hours", action="store_true", help="장 시간 검사 생략 — --broker mock 리허설 전용")
    p.set_defaults(func=cmd_run_day)

    p = sub.add_parser("report", parents=[common], help="일일 리포트(자산·체결·생략 사유·위험 지표·ML 근거)")
    p.add_argument("--date", help="YYYY-MM-DD (기본 오늘)")
    p.add_argument("--out-dir", help="저장 위치(기본 <데이터 폴더>/reports)")
    p.add_argument("--send", action="store_true", help="텔레그램으로 요약 전송(설정돼 있을 때)")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("backtest", parents=[common], help="포트폴리오 백테스트(엔진 v2, 다음 거래일 시가 체결)")
    p.add_argument(
        "--spec",
        dest="strategy_id",
        help="스펙 id·id@v·JSON 경로, 없으면 strategies/legacy/<id>.json (미지정: 기본 지표 점수)",
    )
    p.add_argument("--start", required=True, help="시작일 YYYY-MM-DD")
    p.add_argument("--end", required=True, help="종료일 YYYY-MM-DD")
    p.add_argument("--no-save", action="store_true", help="runs/ 에 저장하지 않는다")
    p.add_argument("--runs-dir", help="결과 저장 위치(기본: 레포 루트 runs/)")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("strategy", help="전략 스펙: list / show / scan / validate / pine / retire")
    ssub = p.add_subparsers(dest="strategy_command", required=True)
    sp = ssub.add_parser("list", parents=[common], help="drafts·approved 스펙 목록")
    sp.set_defaults(func=cmd_strategy_list)
    sp = ssub.add_parser("show", parents=[common], help="스펙 내용")
    sp.add_argument("spec")
    sp.set_defaults(func=cmd_strategy_show)
    sp = ssub.add_parser("validate", parents=[common], help="백테스트 → 합격 판정 → 합격 시 approved 저장")
    _add_validate_args(sp)
    sp = ssub.add_parser("scan", parents=[common], help="전략 전체를 여러 구간에서 비교(승인 저장 안 함)")
    sp.add_argument("ids", nargs="*", help="비교할 스펙 id(기본: drafts 전체)")
    sp.add_argument("--start", help="시작일(주면 config 구간 대신 이 구간 하나만)")
    sp.add_argument("--end", help="종료일")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--no-save", action="store_true", help="runs/ 에 저장하지 않는다")
    sp.add_argument("--runs-dir", help="결과 저장 위치(기본: 레포 루트 runs/)")
    sp.set_defaults(func=cmd_strategy_scan)
    sp = ssub.add_parser("pine", parents=[common], help="Pine Script v6 내보내기(기본 exports/pine/)")
    sp.add_argument("spec", nargs="?")
    sp.add_argument("--all", action="store_true", help="drafts 전체")
    sp.add_argument("--out-dir", help="출력 폴더")
    sp.set_defaults(func=cmd_strategy_pine)
    sp = ssub.add_parser("retire", parents=[common], help="approved 버전을 retired 로")
    sp.add_argument("id")
    sp.add_argument("version", type=int)
    sp.set_defaults(func=cmd_strategy_retire)

    p = sub.add_parser("ml", help="ML 점수(Ridge·LightGBM): compare / train / report / final-eval / list")
    msub = p.add_subparsers(dest="ml_command", required=True)
    mp = msub.add_parser("report", parents=[common], help="워크포워드 + off/rank/weight 비교 → runs/…/ml_compare.md")
    mp.add_argument("spec", help="비교할 전략 스펙(id·id@v·JSON 경로)")
    _add_ml_common(mp)
    mp.set_defaults(func=cmd_ml_report)
    mp.add_argument("--model", choices=["ridge", "lgbm"], help="모델 종류(기본 config/ml.json model_type)")
    mp = msub.add_parser("compare", parents=[common], help="Ridge vs LightGBM 비교 → runs/…/model_compare.md")
    mp.add_argument("spec", nargs="?", help="비교할 스펙(기본 config/ml.json adoption_spec)")
    _add_ml_common(mp)
    mp.set_defaults(func=cmd_ml_compare)
    mp = msub.add_parser("train", parents=[common], help="검증·채택 판정 후 모델 저장(주 1회 재학습)")
    mp.add_argument("--spec", help="샤프 비교에 쓸 스펙(기본 config/ml.json adoption_spec)")
    mp.add_argument("--model-id", help="모델 id(기본 모델종류-날짜-시각)")
    mp.add_argument(
        "--model", choices=["auto", "ridge", "lgbm"], default="auto", help="auto = 둘 다 평가해 통과한 것 중 IC 높은 쪽"
    )
    mp.add_argument("--force", action="store_true", help="재학습 주기 전이라도 학습")
    _add_ml_common(mp)
    mp.set_defaults(func=cmd_ml_train)
    mp = msub.add_parser("final-eval", parents=[common], help="최종 평가 구간을 연다(열 때마다 events 기록)")
    mp.add_argument("model_id")
    mp.add_argument("--again", action="store_true", help="이미 연 적이 있어도 다시 연다(기록됨)")
    _add_ml_common(mp)
    mp.set_defaults(func=cmd_ml_final_eval)
    mp = msub.add_parser("list", parents=[common], help="모델 목록")
    _add_ml_common(mp)
    mp.set_defaults(func=cmd_ml_list)

    p = sub.add_parser("validate", parents=[common], help="= strategy validate")
    _add_validate_args(p)

    p = sub.add_parser("kill", parents=[common], help="비상 정지(live 면 미체결 전량 취소 요청)")
    p.add_argument("reason", nargs="?", default=None)
    p.add_argument("--reason", dest="reason_opt", help="정지 사유")
    p.set_defaults(func=cmd_kill)

    p = sub.add_parser("resume", parents=[common], help="비상 정지 해제(사유 필수)")
    p.add_argument("reason", nargs="?", default=None)
    p.add_argument("--reason", dest="reason_opt", help="해제 사유")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("preflight", parents=[common], help="실전 사전 점검")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("drift", parents=[common], help="백테스트-모의(실전) 괴리 리포트")
    p.add_argument("--from", dest="start", required=True, help="YYYY-MM-DD")
    p.add_argument("--to", dest="end", required=True, help="YYYY-MM-DD(종가가 확정된 날)")
    p.add_argument("--env", choices=["paper", "real", "mock"], default="paper", help="비교할 주문(기본 paper=KIS 모의)")
    p.add_argument("--out-dir", help="저장 위치(기본 <데이터 폴더>/reports)")
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("live", help="실전 전환: readiness / status / enable / disable")
    lsub = p.add_subparsers(dest="live_command", required=True)
    for name, text in (
        ("readiness", "진입 조건 판정"),
        ("status", "실전 활성화 상태"),
        ("enable", "실전 켜기(3중 확인, 사용자가 직접 실행)"),
        ("disable", "실전 즉시 끄기"),
    ):
        lsub.add_parser(name, parents=[common], help=text).set_defaults(func=cmd_live)

    p = sub.add_parser("rebalance", help="코어 몫 리밸런싱: status / propose / approve / reject / step / history")
    rsub = p.add_subparsers(dest="rebalance_command", required=True)
    for name, text in (
        ("status", "현재 비중과 목표 비중"),
        ("propose", "지금 제안 만들기(주문은 내지 않음)"),
        ("approve", "제안 승인 → 주문"),
        ("reject", "제안 거절"),
        ("step", "체결 확인 후 다음 단계(매도 → 매수 → 마감)"),
        ("history", "이력(JSON)"),
    ):
        rp = rsub.add_parser(name, parents=[common], help=text)
        if name in ("approve", "reject"):
            rp.add_argument("run_id", type=int)
        if name == "history":
            rp.add_argument("--limit", type=int, default=20)
        rp.set_defaults(func=cmd_rebalance)

    p = sub.add_parser("orders-resolve", parents=[common], help="LOST 주문을 확인 완료로 표시")
    p.add_argument("client_order_id")
    p.add_argument("--reason", required=True, help="증권사 기록에서 확인한 내용")
    p.set_defaults(func=cmd_orders_resolve)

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
