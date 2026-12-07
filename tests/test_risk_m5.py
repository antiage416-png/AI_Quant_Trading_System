"""M5 위험 — F-R1 사이징(손계산·최소값·엔진/사이클 공통), F-R4 VaR/CVaR·HHI·위험 기여도(실제 비중)."""

from __future__ import annotations

from decimal import Decimal as D

import numpy as np
import pandas as pd
import pytest
from _live import SEMIS, Clock, kst, live_cycle

from qts.backtest.costs import load_costs
from qts.backtest.engine import BacktestParams, run_backtest
from qts.config import Settings
from qts.data.panel import PricePanel
from qts.risk.metrics import portfolio_risk, risk_contributions, var_cvar
from qts.risk.sizing import atr_from_candles, atr_quantity, atr_series, size_buy
from qts.store import Store, queries

BASE = dict(price=40_000, equity=10_000_000, budget=1_200_000, cash=5_000_000, max_position_pct=30, risk_pct=1, atr=2_500, atr_mult=2)  # fmt: skip


# ── 완료 기준: ATR 손계산 2건 ──────────────────────────────────────────────
def test_atr_sizing_hand_calc_1():
    # 자산 1,000만 × 1% = 10만 원. 1주 위험 = 2,500 × 2 = 5,000원 → 20주
    assert atr_quantity(10_000_000, 2_500, 1, 2) == 20
    s = size_buy(**BASE)
    # 예산 120만/4만 = 30, 비중 300만/4만 = 75, 현금 500만/4만 = 125 → ATR 20 이 최소
    assert (s.atr_rule, s.budget_qty, s.weight_cap, s.cash_cap) == (20, 30, 75, 125)
    assert s.final == 20 and s.binding == "atr_rule"


def test_atr_sizing_hand_calc_2_from_wilder_atr():
    rows = [(1200, 1000, 1100), (1300, 1100, 1200), (1500, 1200, 1400), (1400, 1000, 1100)]
    candles = [{"high": h, "low": lo, "close": c} for h, lo, c in rows]
    # TR = 200, max(200, 200, 0) = 200, max(300, 300, 0) = 300, max(400, 0, 400) = 400
    # Wilder(3): 첫 값 (200+200+300)/3 = 233.33, 다음 (233.33×2 + 400)/3 = 288.89 (단순평균이면 300)
    atr = atr_from_candles(candles, 3)
    assert atr == pytest.approx(2600 / 9)
    # 자산 700만 × 0.5% = 35,000 ÷ (288.89 × 1.5 = 433.33) = 80.77 → 80주
    assert atr_quantity(7_000_000, atr, 0.5, 1.5) == 80
    assert atr_from_candles(candles[:2], 3) is None


# ── 완료 기준: 네 상한 중 최소값 ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("change", "binding", "qty"),
    [
        ({"atr": 10_000}, "atr_rule", 5),  # 10만 ÷ 2만
        ({"max_position_pct": 4}, "weight_cap", 10),  # 40만 ÷ 4만
        ({"held_value": 2_900_000}, "weight_cap", 2),  # (300만 − 290만) ÷ 4만
        ({"budget": 300_000}, "budget_qty", 7),
        ({"cash": 130_000}, "cash_cap", 3),
        ({"budget": 30_000}, "budget_qty", 0),  # 주가 > 예산 → 0주(1주라도 사지 않는다)
    ],
)
def test_sizing_takes_minimum_of_four(change, binding, qty):
    s = size_buy(**{**BASE, **change})
    assert (s.binding, s.final) == (binding, qty)
    assert s.final == min(s.atr_rule, s.weight_cap, s.budget_qty, s.cash_cap)


def test_sizing_cost_scale_and_missing_atr():
    assert size_buy(**{**BASE, "cash": 400_000}).cash_cap == 10
    assert size_buy(**{**BASE, "cash": 400_000}, commission_rate=D("0.001")).cash_cap == 9  # 수수료 포함
    assert size_buy(**BASE, scale=0.55).final == 11
    with pytest.raises(ValueError, match="ATR"):
        size_buy(**{**BASE, "atr": None})
    assert size_buy(**{**BASE, "atr": None, "risk_pct": None}).atr_rule is None


def test_atr_series_is_prefix_invariant():
    rng = np.random.default_rng(0)
    c = pd.Series(100 + rng.normal(0, 1, 80).cumsum())
    h, lo = c + rng.random(80), c - rng.random(80)
    full = atr_series(h, lo, c)
    for n in (14, 30, 79):
        pd.testing.assert_series_equal(atr_series(h[:n], lo[:n], c[:n]), full[:n])


# ── 엔진 ────────────────────────────────────────────────────────────────
def _engine_panel():
    from qts.calendar import load_calendar

    days = load_calendar().trading_days("2025-06-02", "2025-07-10")
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    f = {k: pd.DataFrame({"005930.KS": v}, index=idx, dtype="float64") for k, v in
         {"open": 10_000, "high": 10_500, "low": 9_500, "close": 10_000, "volume": 1e6}.items()}  # fmt: skip
    return PricePanel(**f), days


def test_engine_uses_signal_day_atr():
    panel, days = _engine_panel()
    sig = pd.DataFrame({"005930.KS": 0}, index=panel.close.index)
    sig.iloc[20:] = 1
    panel.high.iloc[21:] = 50_000.0  # 체결일부터 변동성 폭증 — 신호일 ATR(1,000)만 써야 한다
    params = BacktestParams(per_trade_budget=D(9_000_000), max_position_pct=D(100), risk_per_trade_pct=D(1))
    costs = load_costs()

    def bought(p):
        r = run_backtest(sig, panel, None, costs, days[0], days[-1], params=p, baseline=False)
        return next(o["qty"] for o in r.orders if o["status"] == "filled")

    assert bought(params) == 50  # 1,000만 × 1% ÷ (1,000 × 2)
    assert bought(BacktestParams(per_trade_budget=D(9_000_000), max_position_pct=D(100))) > 800


def test_engine_skips_when_atr_unavailable():
    panel, days = _engine_panel()
    sig = pd.DataFrame({"005930.KS": 0}, index=panel.close.index)
    sig.iloc[3:6] = 1
    r = run_backtest(sig, panel, None, load_costs(), days[0], days[-1], params=BacktestParams(risk_per_trade_pct=D(1)), baseline=False)  # fmt: skip
    assert {o.get("note") for o in r.orders} == {"atr_unavailable"}


def test_params_take_spec_over_settings():
    s = Settings()
    assert BacktestParams.from_settings(s).risk_per_trade_pct == D("1.0")
    p = BacktestParams.from_settings(s, {"position_sizing": {"risk_per_trade_pct": 0.5, "atr_mult": 3.0}})
    assert (p.risk_per_trade_pct, p.atr_mult) == (D("0.5"), D("3.0"))


# ── 사이클 ──────────────────────────────────────────────────────────────
def test_cycle_uses_same_sizing_and_logs_every_cap(tmp_path):
    cyc = live_cycle(tmp_path, Clock(kst(2026, 12, 4, 9, 0, 30)), risk_per_trade_pct=0.2, risk_sector_cap_pct=0)
    log = cyc.run_cycle()
    by = {o.symbol: o for o in cyc.orders.book.list()}
    assert set(by) == set(SEMIS)
    cash = 10_000_000.0
    for c in log["candidates"]:
        sz = c["sizing"]
        atr = atr_from_candles(cyc.market.candles[c["symbol"]])
        want = size_buy(
            price=c["price"], equity=10_000_000, budget=1_000_000, cash=cash, max_position_pct=30, risk_pct=0.2, atr=atr,
            atr_mult=2, commission_rate=load_costs().commission_rate,
        )  # fmt: skip
        assert sz["atr_rule"] == want.atr_rule and sz["atr"] == pytest.approx(atr)
        assert (sz["weight_cap"], sz["budget_qty"], sz["cash_cap"]) == (want.weight_cap, want.budget_qty, want.cash_cap)
        assert sz["binding"] == "atr_rule" and by[c["symbol"]].qty == want.final == sz["final"]
        assert any("ATR 룰" in r for r in c["reasons"])
        cash -= want.final * c["price"]


def test_cycle_does_not_buy_share_above_budget(tmp_path):
    cyc = live_cycle(tmp_path, Clock(kst(2026, 12, 4, 9, 0, 30)), per_trade_budget=10_000.0)
    log = cyc.run_cycle()
    assert log["orders"] == [] and {x["reason"] for x in log["risk"]["skipped"]} == {"budget"}


# ── F-R4 ────────────────────────────────────────────────────────────────
def _closes(n=300):
    rng = np.random.default_rng(1)
    r = pd.DataFrame({"A": rng.normal(0, 0.03, n), "B": rng.normal(0, 0.005, n)})
    return 1000 * (1 + r).cumprod()


def test_var_cvar_hand_calc():
    r = np.arange(-10, 11) / 100  # −10% … +10% 21개 → 5% 분위 = 아래에서 2번째(−9%)
    var, cvar = var_cvar(r, 0.95)
    assert var == pytest.approx(0.09) and cvar == pytest.approx(0.095)  # (10 + 9) / 2


def test_var_uses_actual_weights_not_equal():
    closes = _closes()
    risky = portfolio_risk({"A": 8e6, "B": 1e6}, 1e7, closes)
    calm = portfolio_risk({"A": 1e6, "B": 8e6}, 1e7, closes)
    even = portfolio_risk({"A": 4.5e6, "B": 4.5e6}, 1e7, closes)
    assert risky["var_pct"] > even["var_pct"] > calm["var_pct"] and risky["cvar_pct"] > risky["var_pct"]
    # 실제 비중(현금 포함)으로 직접 계산한 값과 같다
    rets = closes.pct_change().tail(250)
    var, cvar = var_cvar(rets["A"] * 0.8 + rets["B"] * 0.1)
    assert risky["var_pct"] == pytest.approx(var * 100, abs=1e-4)
    assert risky["cvar_pct"] == pytest.approx(cvar * 100, abs=1e-4) and risky["observations"] == 250
    # 같은 종목을 절반만 투자하면 VaR 도 절반
    half = portfolio_risk({"A": 4e6, "B": 0.5e6}, 1e7, closes)
    assert half["var_pct"] == pytest.approx(risky["var_pct"] / 2, abs=1e-3)


def test_hhi_and_risk_contribution():
    m = portfolio_risk({"A": 3e6, "B": 1e6}, 1e7, _closes())
    assert m["hhi"] == pytest.approx(0.75**2 + 0.25**2) and m["invested_pct"] == pytest.approx(40)
    rc = m["risk_contribution"]
    assert sum(rc.values()) == pytest.approx(1, abs=1e-5) and rc["A"] > 0.9 > m["weights"]["A"]
    # 손계산: 무상관, 변동성 2:1, 비중 동일 → 기여 4:1
    np.testing.assert_allclose(risk_contributions(np.array([0.5, 0.5]), np.diag([0.04, 0.01])), [0.8, 0.2])


def test_risk_edge_cases():
    assert portfolio_risk({}, 1e7, pd.DataFrame())["var_pct"] == 0.0
    assert portfolio_risk({"A": 1e6}, 0, _closes())["var_pct"] is None
    short = portfolio_risk({"A": 1e6}, 1e7, _closes(30))
    assert short["var_pct"] is None and short["missing"] == ["A"] and short["hhi"] == 1
    part = portfolio_risk({"A": 1e6, "Z": 1e6}, 1e7, _closes())
    assert part["missing"] == ["Z"] and "작다" in part["note"] and part["var_pct"] > 0
    one = portfolio_risk({"A": 1e6}, 1e7, _closes())
    assert one["risk_contribution"] == {"A": pytest.approx(1)}


def test_snapshot_keeps_daily_metrics_and_queries_expose(tmp_path):
    store = Store(tmp_path / "s.db", "u", 1e7)
    assert queries.risk_status(store)["var_cvar"] is None
    acct = {"cash_balance": 1, "holdings_value": 1, "total_equity": 2}
    store.record_snapshot("2026-12-04", acct)
    store.update_snapshot_risk("2026-12-04", {"metrics": portfolio_risk({"A": 3e6, "B": 1e6}, 1e7, _closes())})
    store.record_snapshot("2026-12-04", acct, {"orders_today": 3})  # 뒤이은 사이클 스냅샷
    store.record_snapshot("2026-12-07", acct)  # 다음 날 아직 계산 전
    r = queries.risk_status(store)
    assert r["var_cvar"]["date"] == "2026-12-04" and r["var_cvar"]["var_pct"] > 0 and r["hhi"] == 0.625
    assert set(r["risk_contribution"]) == {"A", "B"}
    assert store.snapshots()[0]["risk"]["orders_today"] == 3
    with pytest.raises(ValueError):
        store.update_snapshot_risk("2020-01-01", {})
