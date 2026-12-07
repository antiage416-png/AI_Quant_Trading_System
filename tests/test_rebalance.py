"""M7-A 리밸런싱 코어 — 목표 비중, 밴드·비용, R1~R7 회귀, 칸막이, 이력. MockBroker 와 가짜 시계, 네트워크 없음."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from _live import CANDLES, SEMIS, SYMBOLS, Clock, FakeMarket, kst, live_cycle

from qts.backtest.costs import load_costs
from qts.broker import orders as O
from qts.broker.mock import MockBroker
from qts.data.universe import STOCK_MAP
from qts.engine.execution import REBALANCE, STRATEGY
from qts.engine.halt import emergency_halt, resume
from qts.engine.run_day import RunDay
from qts.rebalance.service import CoreSnapshot, RebalanceError, Rebalancer, plan_orders
from qts.rebalance.sleeve import RebalanceConfig, RebalanceConfigError, Sleeve, load_rebalance_config
from qts.rebalance.weights import ConvergenceError, erc, inverse_vol, min_variance
from qts.risk.metrics import risk_contributions
from qts.store import Store, queries

COSTS = load_costs()
CORE = [s for s in SYMBOLS if STOCK_MAP[s]["sector"] != "반도체" and CANDLES[s][-1]["close"] < 120_000][:4]
CFG = RebalanceConfig(capital_krw=4_000_000, symbols=tuple(CORE), cooldown_days=0, time="none")


def _cov(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n + 5))
    vol = rng.uniform(0.008, 0.05, n)  # 일별 변동성 0.8~5%
    c = a @ a.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d) * np.outer(vol, vol)


# ── 목표 비중 ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", [2, 3, 6, 12])
@pytest.mark.parametrize("seed", range(5))
def test_erc_risk_contributions_equal_within_1pct(n, seed):
    cov = _cov(n, seed)
    w = erc(cov)
    rc = risk_contributions(w, cov)
    assert w.sum() == pytest.approx(1) and (w > 0).all()
    assert np.abs(rc * n - 1).max() < 0.01  # 균등(1/n) 대비 상대 편차 1% 미만
    assert np.abs(rc - 1 / n).max() < 0.01


def test_erc_two_assets_equals_inverse_vol():
    cov = np.array([[0.04, 0.006], [0.006, 0.01]])  # 2종목 ERC 의 해석해 = 역변동성(σ 0.2, 0.1 → 1/3, 2/3)
    assert erc(cov) == pytest.approx([1 / 3, 2 / 3], abs=1e-5)
    assert inverse_vol(cov) == pytest.approx([1 / 3, 2 / 3])


def test_min_variance_matches_closed_form_and_cap():
    cov = np.diag([0.04, 0.01, 0.0025])  # 무상관이면 1/분산 비례
    inv = 1 / np.diag(cov)
    assert min_variance(cov) == pytest.approx(inv / inv.sum(), abs=1e-4)
    w = min_variance(cov, 0.4)
    assert w.max() <= 0.4 + 1e-9 and w.sum() == pytest.approx(1)
    for seed in range(5):
        c = _cov(6, seed)
        assert (lambda x: x @ c @ x)(min_variance(c)) <= (lambda x: x @ c @ x)(erc(c)) + 1e-12


def test_bad_covariance_is_refused():
    with pytest.raises(ValueError, match="겹치는"):
        erc([[0.01, 0.01], [0.01, 0.01]])
    with pytest.raises(ValueError, match="변동성이 0"):
        inverse_vol([[0.0, 0.0], [0.0, 0.01]])
    with pytest.raises(ValueError, match="상한"):
        min_variance(_cov(2), 0.4)


def test_non_convergence_raises(monkeypatch):
    import qts.rebalance.weights as W

    class Stuck:
        message = "stuck"

    def stuck(_f, x0, **_kw):
        r = Stuck()
        r.x = x0  # 시작점(균등)에서 움직이지 않음 = 원본 경사 하강의 실패 모양
        return r

    monkeypatch.setattr(W, "minimize", stuck)
    cov = np.diag([0.04, 0.0025])
    cov[0, 1] = cov[1, 0] = 0.002
    cov3 = _cov(3)
    with pytest.raises(ConvergenceError):
        erc(cov3)
    with pytest.raises(ConvergenceError):
        min_variance(cov)


# ── 설정 ─────────────────────────────────────────────────────────────────
def test_shipped_config_is_valid_and_needs_approval():
    cfg = load_rebalance_config()
    assert cfg.auto_execute is False and not cfg.active("real")


def test_default_config_is_off():
    cfg = RebalanceConfig()
    assert cfg.capital_krw == 0 and cfg.auto_execute is False
    assert not any(cfg.active(e) for e in ("mock", "paper", "real"))


def test_real_environment_cannot_be_enabled():
    with pytest.raises(RebalanceConfigError, match="environments"):
        replace(CFG, environments=("real",))
    assert not CFG.active("real")


@pytest.mark.parametrize(
    "bad", [{"invest_pct": 101}, {"method": "max_sharpe"}, {"symbols": ("005930.KS", "999999.KS")}, {"time": "daily"}]
)
def test_invalid_config(bad):
    with pytest.raises(RebalanceConfigError):
        replace(CFG, **bad)


# ── 밴드·비용(R7) ────────────────────────────────────────────────────────
def _snap(cash, held, prices):
    sl = Sleeve(1_000_000, cash, 0.0, {}, {})
    return CoreSnapshot(sl, prices, held, dict(held))


A, B = CORE[0], CORE[1]
PLAN_CFG = replace(CFG, min_order_krw=0)
DAY = date(2026, 12, 4)


def test_inside_band_no_orders():
    snap = _snap(100_000, {A: 47, B: 43}, {A: 10_000, B: 10_000})  # 47% / 43% / 현금 10%
    orders, _ = plan_orders(snap, {A: 45.0, B: 45.0}, PLAN_CFG, COSTS, DAY)  # 이탈이 정확히 ±2%p
    assert orders == []
    orders, _ = plan_orders(snap, {A: 44.9, B: 45.1}, PLAN_CFG, COSTS, DAY)  # 밴드를 막 넘음
    assert {(o["symbol"], o["side"], o["qty"]) for o in orders} == {(A, "sell", 2), (B, "buy", 2)}


def test_buys_pay_costs_and_never_exceed_core_cash():
    snap = _snap(1_000_000, {}, {A: 10_000})
    orders, _ = plan_orders(snap, {A: 100.0}, PLAN_CFG, COSTS, DAY)
    assert orders[0]["qty"] == 99  # 비용이 없으면 100주, 슬리피지·수수료를 내면 99주
    assert orders[0]["fee"] > 0


def test_sell_tax_reduces_buy_room():
    snap = _snap(0, {A: 100}, {A: 10_000, B: 10_000})
    orders, _ = plan_orders(snap, {A: 0.0, B: 100.0}, PLAN_CFG, COSTS, DAY)
    sell, buy = orders
    assert sell["side"] == "sell" and sell["qty"] == 100 and sell["tax"] > 0
    assert buy["side"] == "buy" and buy["qty"] == 99


def test_removed_symbol_is_sold_even_inside_band():
    snap = _snap(990_000, {A: 1}, {A: 10_000})
    orders, _ = plan_orders(snap, {}, replace(CFG, min_order_krw=100_000), COSTS, DAY)
    assert [(o["symbol"], o["side"], o["qty"]) for o in orders] == [(A, "sell", 1)]


# ── 실행 ─────────────────────────────────────────────────────────────────
def _reb(tmp_path, cfg=CFG, *, t=None, broker_kw=None, **settings):
    clock = Clock(t or kst(2026, 12, 4, 9, 5))
    market = FakeMarket()
    broker = MockBroker(10_000_000, clock=clock, price_fn=lambda code: _px(market, code), **(broker_kw or {}))
    cyc = live_cycle(tmp_path, clock, market=market, broker=broker, **settings)
    cyc.core = cfg
    return clock, market, broker, Rebalancer(cyc)


def _px(market, code):
    return market.quote(next(s for s in SYMBOLS if s.startswith(code)))["price"]


def _placed(broker, side=None):
    return [c for c in broker.calls if c[0] == "place_order" and side in (None, c[2])]


def _step(clock, reb):
    clock.advance(minutes=2)
    reb.orders.confirm()
    return reb.advance()


def _fund(clock, reb):
    """첫 매수까지 끝낸다."""
    rid = reb.propose()["run_id"]
    reb.approve(rid)
    assert _step(clock, reb)["status"] == "done"
    return rid


def test_proposal_places_nothing_until_approved(tmp_path):
    clock, market, broker, reb = _reb(tmp_path)
    out = reb.check()
    assert out["status"] == "proposed" and out["trigger"] == "DRIFT"
    assert _placed(broker) == []
    reb.approve(out["run_id"])
    assert len(_placed(broker)) == len(out["orders"]) > 0
    assert {o.origin for o in reb.orders.book.list()} == {REBALANCE}


# R1 회귀(완료 기준) ------------------------------------------------------
def test_r1_open_orders_do_not_duplicate_on_drift(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, replace(CFG, auto_execute=True), broker_kw={"fill_policy": "never"})
    first = reb.check()
    n = len(_placed(broker))
    assert first["trigger"] == "DRIFT" and n > 0
    for _ in range(5):  # 체결 전 DRIFT 점검을 되풀이해도 주문이 늘지 않는다
        clock.advance(minutes=2)
        reb.orders.confirm()
        reb.advance()
        out = reb.check()
        assert out["run_id"] is None
    assert len(_placed(broker)) == n


@pytest.mark.parametrize("status", [O.ACCEPTED, O.UNKNOWN, O.LOST])
def test_r1_leftover_order_without_active_run_blocks_new_proposal(tmp_path, status):
    """실행 기록이 이미 마감됐어도 끝나지 않은 코어 주문이 남아 있으면 새로 내지 않는다."""
    clock, market, broker, reb = _reb(tmp_path, broker_kw={"fill_policy": "never"})
    rid = reb.propose()["run_id"]
    reb.approve(rid)
    reb._move(rid, "buying", "incomplete")
    if status != O.ACCEPTED:
        for o in reb.orders.book.list():
            reb.store.conn.execute("UPDATE orders SET status = ? WHERE id = ?", (status, o.id))
        reb.store.conn.commit()
    n = len(_placed(broker))
    assert "끝나지 않은 코어 주문" in reb.check()["reason"]
    assert "끝나지 않은 코어 주문" in reb.propose()["reason"]
    assert len(_placed(broker)) == n


def test_r1_open_orders_count_as_held(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, broker_kw={"fill_policy": "never"})
    targets = reb.targets()
    reb.approve(reb.propose()["run_id"])
    snap = reb.snapshot()
    assert snap.held == {} and set(snap.effective) == set(CORE)
    assert plan_orders(snap, targets, CFG, COSTS, DAY)[0] == []


def test_r1_cooldown_after_run(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, replace(CFG, cooldown_days=5))
    _fund(clock, reb)
    market.quotes[A] = market.quote(A)["price"] * 1.6
    assert "쿨다운" in reb.check()["reason"]
    clock.advance(days=6)
    assert reb.check()["trigger"] == "DRIFT"


# R2 매도 체결 뒤 매수 -----------------------------------------------------
def _drifted(tmp_path, **kw):
    clock, market, broker, reb = _reb(tmp_path, **kw)
    _fund(clock, reb)
    market.quotes[A] = market.quote(A)["price"] * 1.6
    clock.advance(days=3)  # 12-07 월요일
    reb.store.risk["slots"] = {}  # 쿨다운 슬롯은 실제 시계를 쓰므로 3일이 지난 것을 직접 반영
    reb.store.save()
    broker.calls.clear()
    return clock, market, broker, reb


def test_r2_buys_wait_for_sell_fills(tmp_path):
    clock, market, broker, reb = _drifted(tmp_path)
    broker.fill_policy = "never"
    out = reb.check()
    assert {o["side"] for o in out["orders"]} == {"buy", "sell"}
    assert reb.approve(out["run_id"])["status"] == "selling"
    assert _placed(broker, "sell") and not _placed(broker, "buy")
    assert _step(clock, reb)["status"] == "selling" and not _placed(broker, "buy")  # 아직 미체결
    broker.fill_policy = "immediate"
    _step(clock, reb)
    assert _placed(broker, "buy")


def test_r2_cancelled_sell_does_not_fund_buys(tmp_path):
    clock, market, broker, reb = _drifted(tmp_path)
    broker.fill_policy = "never"
    out = reb.check()
    reb.approve(out["run_id"])
    clock.advance(minutes=31)
    reb.orders.confirm()  # 30분 미체결 → 취소 요청
    run = _step(clock, reb)
    cash = reb.snapshot().sleeve
    spent = sum(q * p for _, _, side, q, p in _placed(broker, "buy"))
    assert spent <= cash.cash and run["status"] in ("buying", "failed")


def test_r2_lost_sell_stops_buys(tmp_path):
    clock, market, broker, reb = _drifted(tmp_path)
    broker.fill_policy = "never"
    broker.inject("timeout_drop")
    reb.approve(reb.check()["run_id"])
    clock.advance(minutes=40)
    reb.orders.confirm()
    run = _step(clock, reb)
    assert any(o.status == O.LOST for o in reb.run_orders(run["id"]))
    assert not _placed(broker, "buy") and "LOST" in run["note"]


def test_kill_switch_stops_buys_and_approval(tmp_path):
    clock, market, broker, reb = _drifted(tmp_path)
    broker.fill_policy = "never"
    reb.approve(reb.check()["run_id"])
    emergency_halt(reb.store, reb.orders, "점검")
    run = _step(clock, reb)
    assert run["status"] == "failed" and "비상정지" in run["note"] and not _placed(broker, "buy")
    resume(reb.store, "끝")
    rid = reb.propose()["run_id"]
    emergency_halt(reb.store, reb.orders, "점검")
    with pytest.raises(RebalanceError, match="비상정지"):
        reb.approve(rid)


def test_day_change_finishes_without_buys(tmp_path):
    clock, market, broker, reb = _drifted(tmp_path)
    broker.fill_policy = "never"
    reb.approve(reb.check()["run_id"])
    clock.advance(days=1)
    reb.orders.confirm()
    assert "날이 바뀌어" in reb.advance()["note"] and not _placed(broker, "buy")


def test_crash_while_placing_never_places_again(tmp_path):
    clock, market, broker, reb = _drifted(tmp_path)
    out = reb.check()
    reb._move(out["run_id"], "proposed", "placing_sells", approved_at=O.now_iso(clock()))
    assert reb.advance()["status"] == "placing_sells" and _placed(broker) == []  # 다른 프로세스가 내는 중
    clock.advance(minutes=11)
    reb.advance()
    assert not _placed(broker, "sell")


def test_approve_only_once_and_only_in_session(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, t=kst(2026, 12, 4, 8, 30))
    rid = reb.propose()["run_id"]
    with pytest.raises(RebalanceError, match="장 시작 전"):
        reb.approve(rid)
    clock.advance(hours=1)
    reb.approve(rid)
    n = len(_placed(broker))
    with pytest.raises(RebalanceError):
        reb.approve(rid)
    assert len(_placed(broker)) == n


def test_proposal_expires_and_reject(tmp_path):
    clock, market, broker, reb = _reb(tmp_path)
    rid = reb.propose()["run_id"]
    clock.advance(hours=25)
    with pytest.raises(RebalanceError, match="expired"):
        reb.approve(rid)
    rid = reb.propose()["run_id"]
    assert reb.reject(rid)["status"] == "rejected" and _placed(broker) == []


# R3 / 위험 한도 -----------------------------------------------------------
def test_r3_unheld_symbols_are_quoted_and_failure_skips_only_that_one(tmp_path):
    clock, market, broker, reb = _reb(tmp_path)
    market.fail_quotes.add(A)
    out = reb.propose()
    assert A in out["skipped"] and {o["symbol"] for o in out["orders"]} == set(CORE) - {A}


def test_account_position_cap_still_applies(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, risk_max_position_pct=5.0)
    reb.approve(reb.propose()["run_id"])
    for _, _sym, _side, q, p in _placed(broker):
        assert q * p <= 10_000_000 * 0.05 * 1.01


def test_daily_order_limit_still_applies(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, risk_max_orders_per_day=1)
    reb.approve(reb.propose()["run_id"])
    assert len(_placed(broker)) == 1


def test_daily_loss_halts(tmp_path):
    from qts.risk import risk_guard

    clock, market, broker, reb = _reb(tmp_path)
    rid = reb.propose()["run_id"]
    reb.store.risk["day_start_equity"] = {risk_guard.today_key(): 20_000_000.0}
    reb.store.save()
    reb.approve(rid)
    assert _placed(broker) == [] and reb.store.risk["kill_switch"] is True


# ── 트리거 ───────────────────────────────────────────────────────────────
def test_time_and_cashflow_triggers(tmp_path):
    cfg = replace(CFG, time="monthly", drift_pct=0)
    clock, market, broker, reb = _reb(tmp_path, cfg)
    out = reb.check()
    assert out["trigger"] == "TIME"
    reb.approve(out["run_id"])
    _step(clock, reb)
    assert "트리거 없음" in reb.check()["reason"]  # 이번 달은 처리함
    reb.cfg = reb.cycle.core = replace(cfg, capital_krw=5_000_000)  # 원금 100만 원 추가
    assert reb.check()["trigger"] == "CASHFLOW"


# ── 칸막이 ───────────────────────────────────────────────────────────────
def test_core_and_strategy_do_not_sell_each_other(tmp_path):
    clock, market, broker, reb = _reb(tmp_path)
    _fund(clock, reb)
    mgr = reb.orders
    acct = mgr.account()
    held = acct.qty(A)
    assert held > 0 and mgr.bot_positions(acct) == {}  # 전략 사이클이 보는 보유에는 코어가 없다
    assert mgr.sellable(A, held, acct)[0] == 0
    assert mgr.sellable(A, held, acct, REBALANCE)[0] == held
    assert mgr.reconcile(acct) == {"mismatch": [], "mismatch_count": 0, "outside_bot": []}  # 둘 다 봇 소유 범위
    # 전략이 같은 종목을 사면 각자 자기 몫만
    px = int(market.quote(A)["price"] // 1000 * 1000)
    mgr.submit(symbol=A, name="", side="buy", qty=3, limit_price=px, ref_price=px, signal_price=px,
               holdings_before=held, cycle_id=None)  # fmt: skip
    clock.advance(minutes=2)
    mgr.confirm()
    acct = mgr.account()
    assert mgr.sellable(A, 999, acct, STRATEGY)[0] == 3 and mgr.sellable(A, 999, acct, REBALANCE)[0] == held
    # 사용자가 앱에서 일부를 팔아 실제 보유가 모자라면 합이 실제 보유를 넘지 않는다
    broker.state["holdings"][A[:6]]["quantity"] = held
    acct = mgr.account()
    assert mgr.bot_positions(acct)[A]["quantity"] + mgr.bot_positions(acct, REBALANCE)[A]["quantity"] == held


def test_strategy_does_not_spend_core_cash(tmp_path):
    """코어 원금 900만 원 → 계좌 1,000만 원 중 전략은 100만 원까지만 쓴다(코어가 아직 사지 않았어도)."""
    clock, market, broker, reb = _reb(
        tmp_path, replace(CFG, capital_krw=9_000_000), per_trade_budget=3_000_000.0, risk_per_trade_pct=0
    )
    log = reb.cycle.run_cycle()
    spent = sum(q * p for _, _, _, q, p in _placed(broker))
    assert 0 < spent <= 1_000_000 and log["risk"]["core"]["capital"] == 9_000_000
    assert log["risk"]["cash_available"] == pytest.approx(1_000_000)


def test_core_off_leaves_strategy_unchanged(tmp_path):
    clock, market, broker, reb = _reb(tmp_path / "a")
    reb.cycle.core = RebalanceConfig()
    log = reb.cycle.run_cycle()
    assert "core" not in log["risk"] and log["risk"]["cash_available"] == pytest.approx(10_000_000)


def test_core_cash_tracks_fills_with_costs(tmp_path):
    clock, market, broker, reb = _reb(tmp_path)
    _fund(clock, reb)
    buys = [o for o in reb.orders.book.list() if o.origin == REBALANCE]
    want = 4_000_000 - sum(o.avg_fill_price * o.qty + int(o.avg_fill_price * o.qty * 0.000140527) for o in buys)
    assert reb.snapshot().sleeve.cash == pytest.approx(want, abs=0.01)
    assert reb.snapshot().sleeve.cash >= 0


def test_core_order_does_not_block_strategy_stop(tmp_path):
    """같은 날 코어가 판 종목이라도(체결 완료) 전략의 매도는 막지 않는다. 쿨다운 슬롯도 따로다."""
    clock, market, broker, reb = _drifted(tmp_path)
    reb.approve(reb.check()["run_id"])
    _step(clock, reb)
    mgr = reb.orders
    assert mgr.ordered_today(A, "sell", REBALANCE) is not None and mgr.ordered_today(A, "sell") is None
    assert f"{A}:sell" not in reb.store.risk["slots"]


# ── 이력(완료 기준) ──────────────────────────────────────────────────────
def test_history_before_target_after(tmp_path):
    clock, market, broker, reb = _reb(tmp_path)
    rid = reb.propose()["run_id"]
    reb.approve(rid)
    h = queries.rebalance_history(reb.store)[0]
    assert h["id"] == rid and h["after"] is None  # R5: 접수만 된 상태에서는 기록하지 않는다
    assert h["before"]["CASH"] == 100 and len(h["orders"]) == len(CORE)
    _step(clock, reb)
    db = queries.open_readonly(reb.store.path, reb.store.user_id)
    h = queries.rebalance_history(db)[0]
    assert h["status"] == "done" and h["finished_at"] and h["after"]["CASH"] < 50
    assert set(h["before"]) == set(h["target"]) == set(h["after"]) == {*CORE, "CASH"}
    for w in (h["before"], h["target"], h["after"]):
        assert sum(w.values()) == pytest.approx(100, abs=0.01)
    for s in CORE:
        assert abs(h["after"][s] - h["target"][s]) <= 4  # 정수 수량·현금 한도만큼만 차이
    assert all(o["origin"] == "rebalance" and o["status"] == "FILLED" for o in h["orders"])
    json.dumps(h)


def test_after_uses_filled_quantity_only(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, broker_kw={"fill_policy": "partial"})
    rid = reb.propose()["run_id"]
    reb.approve(rid)
    clock.advance(minutes=2)
    reb.orders.confirm()  # 절반만 체결
    broker.fill_policy = "never"
    reb.advance()
    assert queries.rebalance_history(reb.store)[0]["after"] is None
    clock.advance(minutes=31)
    reb.orders.confirm()
    run = _step(clock, reb)
    assert run["status"] == "incomplete" and 30 < run["after"]["CASH"] < 70


def test_history_on_old_db_is_empty(tmp_path):
    st = Store(tmp_path / "o.db", "u", 1_000)
    st.conn.execute("DROP TABLE rebalance_runs")
    assert queries.rebalance_history(st) == []


# ── run-day ──────────────────────────────────────────────────────────────
def test_run_day_drives_rebalance_to_the_end(tmp_path):
    clock, market, broker, reb = _reb(
        tmp_path, replace(CFG, auto_execute=True), t=kst(2026, 12, 4, 8, 50), selected_symbols=SEMIS[:1]
    )
    r = RunDay(reb.cycle, clock=clock, sleep=clock.sleep, reports_dir=tmp_path / "r").run()
    assert r["status"] == "ok" and r["rebalance"]["trigger"] == "DRIFT" and r["reconcile"]["mismatch_count"] == 0
    h = queries.rebalance_history(reb.store)[0]
    assert h["status"] == "done" and h["after"]


def test_run_day_executes_proposal_approved_midday(tmp_path):
    clock, market, broker, reb = _reb(tmp_path, t=kst(2026, 12, 4, 8, 50), custom_buy_score=99)

    def sleep(sec):
        clock.sleep(sec)
        p = reb.pending()
        if p and clock().astimezone().timestamp() >= kst(2026, 12, 4, 10, 0).timestamp():
            reb.approve(p["id"])  # 다른 터미널의 승인

    RunDay(reb.cycle, clock=clock, sleep=sleep, reports_dir=tmp_path / "r").run()
    assert queries.rebalance_history(reb.store)[0]["status"] == "done"


def test_r1_active_run_blocks_between_sell_and_buy(tmp_path):
    """매도는 다 체결됐고 매수는 아직 안 낸 틈에도 새 제안을 만들지 않는다."""
    clock, market, broker, reb = _drifted(tmp_path)
    rid = reb.check()["run_id"]
    reb.approve(rid)
    clock.advance(minutes=2)
    reb.orders.confirm()
    assert not reb.orders.book.list(O.OPEN) and reb.active()["status"] == "selling"
    assert "진행 중" in reb.check()["reason"] and "진행 중" in reb.propose()["reason"]
