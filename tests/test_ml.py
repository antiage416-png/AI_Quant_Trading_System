"""M3 ML — 라벨 누수·purge/embargo·노이즈 위양성·미래 섞은 피처·combine·레지스트리·final-eval 기록·사이클 연결.

모두 네트워크 없이 합성(mock) 시세로 돈다.
"""

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from qts.backtest.costs import load_costs
from qts.backtest.data import weekday_calendar
from qts.backtest.engine import BacktestParams, run_backtest
from qts.config import Settings
from qts.data.panel import mock_panel
from qts.data.universe import QUANT_STOCKS
from qts.ml import registry
from qts.ml.evaluate import daily_ic, evaluate, ic_summary
from qts.ml.features import FEATURES, cross_section_zscore, forward_return, panel_dataset, resolve_features
from qts.ml.model import RidgeModel, prepare, to_scores
from qts.ml.pipeline import (
    MlConfig,
    backtest_window,
    build_dataset,
    fit_final,
    judge_adoption,
    latest_scores,
    run_evaluation,
    train_and_register,
    write_report,
)
from qts.ml.walkforward import run_walkforward, train_mask
from qts.strategy.signal import combine, ml_weight
from qts.strategy.spec import StrategySpec
from qts.validation.prefix import find_changed_prefixes

SYMBOLS = [s["symbol"] for s in QUANT_STOCKS][:12]
CFG = MlConfig.load()
CAL = weekday_calendar(2021, 2026)
PANEL = mock_panel(SYMBOLS, CAL.trading_days("2021-03-01", "2026-11-30"))
INPUTS = (PANEL, CAL, ["테스트 합성 시세"])
SETTINGS = replace(Settings.from_env(), market_data_source="mock")


@pytest.fixture(scope="module")
def data():
    return build_dataset(PANEL, CFG)


def _spec(**kw) -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "id": "ml-test",
            "universe": SYMBOLS,
            "entry": "sma(close, 5) > sma(close, 20)",
            "exit": "sma(close, 5) < sma(close, 20)",
            "indicator": "close / sma(close, 20) - 1",
            "position_sizing": {"max_symbols": 3},
            **kw,
        }
    )


# ── 라벨 누수 (F-M3) ──────────────────────────────────────────────────────


def test_last_h_rows_have_no_label_and_are_not_trained():
    df = pd.DataFrame(
        {"close": [100.0, 101, 102, 103, 104, 105, 106, 107]}, index=pd.bdate_range("2025-01-01", periods=8)
    )
    label, end = forward_return(df, 5)
    assert label.iloc[:3].tolist() == pytest.approx([105 / 100 - 1, 106 / 101 - 1, 107 / 102 - 1])
    assert label.iloc[-5:].isna().all() and end.iloc[-5:].isna().all()
    assert end.iloc[0] == df.index[5]

    ds = prepare(panel_dataset(PANEL, CFG.features, 5), CFG.features, "pooled")
    train = RidgeModel.trainable(ds, CFG.features)
    for sym in SYMBOLS:
        last5 = ds.loc[ds["symbol"] == sym, "date"].iloc[-5:]
        assert ds.loc[ds["symbol"] == sym, "label"].iloc[-5:].isna().all()
        assert not train.loc[train["symbol"] == sym, "date"].isin(last5).any(), sym


def test_dataset_is_sealed_at_validation_end(data):
    """train/report 데이터는 최종 평가 구간 가격을 보지 않는다: 라벨 끝 ≤ 검증 끝, 검증 끝 h행은 라벨 없음."""
    val_end = CFG.period("validation")[1]
    assert data["date"].max() <= val_end
    assert data["label_end"].dropna().max() <= val_end
    last_days = sorted(data["date"].unique())[-CFG.horizon :]
    assert data.loc[data["date"].isin(last_days), "label"].isna().all()


def test_final_model_training_matrix_has_no_unlabeled_rows(data):
    ev = run_evaluation(SETTINGS, CFG, None, inputs=INPUTS)
    model, info = fit_final(ev)
    assert pd.Timestamp(info["label_until"]) <= CFG.period("validation")[1]
    days = sorted(ev.data["date"].unique())
    assert pd.Timestamp(info["trained_until"]) == days[-CFG.horizon - 1]  # 마지막 h일은 빠짐


def test_purge_embargo_gap_and_no_overlap(data):
    dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    preds, folds = run_walkforward(
        data,
        features=CFG.features,
        periods=CFG.periods,
        horizon=CFG.horizon,
        purge=CFG.purge,
        embargo=CFG.embargo,
        test_months=CFG.test_months,
        alpha=CFG.ridge_alpha,
        mode="pooled",
    )
    assert len(folds) == 8 and not any(f.skipped for f in folds)
    for f in folds:
        t0 = pd.Timestamp(f.test_start)
        mask = train_mask(data, dates, CFG.periods["development"]["start"], t0, CFG.purge, CFG.embargo)
        train = data.loc[mask]
        test = data.loc[(data["date"] >= t0) & (data["date"] <= pd.Timestamp(f.test_end))]
        assert not set(train["date"]) & set(test["date"])  # 날짜 겹침 없음
        assert train["label_end"].max() < t0  # 학습 라벨이 검증 구간에 닿지 않음
        gap = dates.searchsorted(t0) - dates.searchsorted(train["date"].max()) - 1
        assert gap == CFG.purge + CFG.embargo == f.gap_days == 10
        # 간격 안의 날짜(purge + embargo)는 학습에도 검증에도 없다
        purge_days = set(dates[dates.searchsorted(t0) - gap : dates.searchsorted(t0)])
        assert not purge_days & set(train["date"]) and not purge_days & set(test["date"])
        assert train["date"].min() >= pd.Timestamp(CFG.periods["development"]["start"])
    # 표본 외 예측만 이어 붙인다: 검증 구간 안, 날짜·종목 중복 없음
    assert preds["date"].min() >= CFG.period("validation")[0]
    assert not preds.duplicated(["date", "symbol"]).any()


def test_purge_shorter_than_horizon_is_rejected(data):
    with pytest.raises(ValueError):
        run_walkforward(
            data, features=CFG.features, periods=CFG.periods, horizon=5, purge=3, embargo=5,
            test_months=3, alpha=1.0, mode="pooled",
        )  # fmt: skip


# ── 피처 ─────────────────────────────────────────────────────────────────


def test_price_level_features_rejected():
    for name in ("close", "macd", "atr", "volume"):
        with pytest.raises(ValueError):
            resolve_features([name])
    # 기본 피처는 가격 척도에 무관(가격 ×10 이어도 같은 값)
    df = PANEL.close[[SYMBOLS[0]]].rename(columns={SYMBOLS[0]: "close"})
    for f in ("open", "high", "low", "volume"):
        df[f] = getattr(PANEL, f)[SYMBOLS[0]]
    a = pd.DataFrame({k: fn(df) for k, fn in FEATURES.items()})
    scaled = df.copy()
    scaled[["open", "high", "low", "close"]] *= 10
    b = pd.DataFrame({k: fn(scaled) for k, fn in FEATURES.items()})
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_cross_section_zscore_by_date():
    df = pd.DataFrame({"date": ["d1"] * 4 + ["d2"] * 2, "symbol": list("abcdab"), "x": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0]})
    z = cross_section_zscore(df, ["x"], clip=3, min_count=3)
    d1 = z.loc[z["date"] == "d1", "x"]
    assert d1.mean() == pytest.approx(0) and d1.std(ddof=0) == pytest.approx(1)
    assert z.loc[z["date"] == "d2", "x"].isna().all()  # 종목 수 부족


# ── 위양성 방지: 노이즈 피처 ──────────────────────────────────────────────


def _noise_feature(k: int, seed: int):
    def f(df: pd.DataFrame) -> pd.Series:
        rng = np.random.RandomState([seed, k, int(df["close"].iloc[0]) % (2**31)])
        return pd.Series(rng.standard_normal(len(df)), index=df.index)  # 앞 N개가 같다 → 접두사 불변

    return f


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_features_are_not_adopted(seed):
    reg = {f"noise{k}": _noise_feature(k, seed) for k in range(5)}
    cfg = replace(CFG, features=list(reg))
    ev = run_evaluation(SETTINGS, cfg, _spec() if seed == 0 else None, inputs=INPUTS, registry_=reg)
    checks = {c["name"]: c for c in ev.verdict["checks"]}
    assert ev.verdict["adopted"] is False
    # IC 기준 자체가 떨어져야 한다(샤프 비교가 없어서가 아니라)
    assert not (checks["ic_mean"]["ok"] and checks["ic_positive_ratio"]["ok"])
    assert abs(ev.ev["ic"]["ic_mean"]) < 0.06  # 12종목이라 날짜별 IC 잡음이 크다


def test_adoption_requires_spec_comparison():
    ev = {"ic": {"ic_mean": 0.5, "ic_positive_ratio": 0.9}}
    v = judge_adoption(ev, None, CFG)
    assert v["adopted"] is False and v["checks"][-1]["ok"] is False


# ── 미래 수익률을 섞은 피처: IC 비정상 + 접두사 테스트에서 잡힘 ──────────────


def _leak(df: pd.DataFrame) -> pd.Series:
    return df["close"].shift(-5) / df["close"] - 1  # 일부러 미래 5일 수익률


def test_future_leak_feature_has_abnormal_ic_and_fails_prefix():
    reg = {**FEATURES, "leak": _leak}
    cfg = replace(CFG, features=["ret_5", "rsi14", "leak"])
    ev = run_evaluation(SETTINGS, cfg, None, inputs=INPUTS, registry_=reg)
    assert ev.ev["ic"]["ic_mean"] > 0.5  # 정상 피처로는 나올 수 없는 값
    assert ev.ev["ic"]["ic_positive_ratio"] > 0.95
    df = pd.DataFrame({f: getattr(PANEL, f)[SYMBOLS[0]] for f in ("open", "high", "low", "close", "volume")}).iloc[:150]
    assert find_changed_prefixes(df, _leak, list(range(20, 150)))  # 접두사 불변 위반으로 잡힘


# ── 평가 지표 ───────────────────────────────────────────────────────────────


def test_ic_and_scores():
    rows = []
    for d in pd.bdate_range("2025-01-01", periods=12):
        for i in range(6):
            rows.append({"date": d, "symbol": f"s{i}", "pred": float(i), "label": float(i) * 0.01})
    pred = pd.DataFrame(rows)
    ic = daily_ic(pred)
    assert (ic == 1.0).all() and len(ic) == 12
    s = ic_summary(ic, 5)
    assert s["ic_mean"] == 1.0 and s["ic_positive_ratio"] == 1.0 and s["nonoverlap_days"] == 3
    sc = to_scores(pred)
    assert sc[pred["symbol"] == "s5"].eq(1.0).all() and sc[pred["symbol"] == "s0"].eq(0.0).all()
    ev = evaluate(pred.assign(fold=0))
    assert ev["quantile"]["spread_mean"] == pytest.approx(0.05)


# ── combine (§4.3) ──────────────────────────────────────────────────────────


def test_combine_modes():
    cands = ["a", "b", "c", "d"]
    ml = {"a": 0.1, "b": 0.9, "c": None, "d": 0.5}
    off = combine(cands, ml, "off")
    assert off.symbols == cands and set(off.weights.values()) == {1.0}
    r = combine(cands, ml, "rank", max_symbols=2)
    assert r.symbols == ["b", "d"] and r.ranks == {"b": 1, "d": 2, "a": 3}
    assert combine(cands, ml, "rank").symbols == ["b", "d", "a", "c"]  # 점수 없는 종목은 뒤
    w = combine(cands, ml, "weight")
    assert w.symbols == cands
    assert w.weights == {"a": pytest.approx(0.55), "b": pytest.approx(0.95), "c": 0.5, "d": 0.75}
    assert ml_weight(2.0) == 1.0 and ml_weight(-1) == 0.5


def test_combine_falls_back_to_off_when_not_adopted():
    res = combine(["a", "b"], {"a": 0.0, "b": 1.0}, "rank", adopted=False)
    assert res.use == "off" and res.symbols == ["a", "b"] and res.warnings
    res = combine(["a", "b"], None, "weight")
    assert res.use == "off" and res.warnings


def test_engine_qty_scale_halves_quantity():
    days = CAL.trading_days("2025-01-02", "2025-03-31")
    panel = mock_panel(SYMBOLS[:2], CAL.trading_days("2024-10-01", "2025-03-31"))
    state = pd.DataFrame(1, index=panel.close.index, columns=panel.symbols)
    costs = load_costs(SETTINGS.costs_path)
    params = BacktestParams(max_symbols=2)
    full = run_backtest(state, panel, None, costs, days[0], days[-1], params=params, calendar=CAL, baseline=False)
    half = run_backtest(
        state, panel, None, costs, days[0], days[-1], params=params, calendar=CAL, baseline=False,
        qty_scale=pd.DataFrame(0.5, index=panel.close.index, columns=panel.symbols),
    )  # fmt: skip
    q_full = [o["qty"] for o in full.orders if o["status"] == "filled"]
    q_half = [o["qty"] for o in half.orders if o["status"] == "filled"]
    assert q_half == [int(Decimal(q) * Decimal("0.5")) for q in q_full]


# ── 비교 백테스트 구간 선택 ─────────────────────────────────────────────────


def test_backtest_window_skips_unregistered_years_and_missing_days():
    from qts.calendar import KrxCalendar

    cal = KrxCalendar({}, [2025])
    days = cal.trading_days("2025-01-02", "2025-06-30")
    p = mock_panel(SYMBOLS[:3], CAL.trading_days("2024-06-03", "2025-06-30"))
    p.close.loc[pd.Timestamp("2025-03-03"), SYMBOLS[1]] = np.nan  # 하루 결측
    a, b, syms, notes = backtest_window(p, cal, SYMBOLS[:3], "2024-07-01", "2025-06-30")
    assert syms == SYMBOLS[:3]
    assert (a, b) == (pd.Timestamp("2025-03-04").date(), days[-1])
    assert any("2024년" in n for n in notes) and any("누락" in n for n in notes)


# ── 레지스트리·리포트·final-eval ─────────────────────────────────────────────


def test_registry_roundtrip_and_tamper(tmp_path):
    ev = run_evaluation(SETTINGS, CFG, _spec(), inputs=INPUTS)
    out = write_report(ev, SETTINGS, tmp_path / "runs")
    text = (out / "ml_compare.md").read_text(encoding="utf-8")
    for word in ("표본 외 IC", "off(규칙만)", "rank(ML 순위)", "weight(ML 수량 가중)", "B&H", "채택 판정"):
        assert word in text
    assert (out / "oos_predictions.csv").exists()
    mid, path, meta = train_and_register(ev, SETTINGS, model_id="m-test", models_root=tmp_path / "models")
    for key in ("features", "trained_until", "label_until", "validation", "code_checksum", "periods_hash", "adopted"):
        assert key in meta
    model, meta2 = registry.load_model("m-test", tmp_path / "models")
    assert model.features == CFG.features and meta2["model_id"] == "m-test"
    with pytest.raises(registry.ModelError):
        registry.save_model("m-test", model, meta, tmp_path / "models")  # 덮어쓰기 금지
    body = json.loads((path / "model.json").read_text())
    body["params"]["intercept"] += 1
    (path / "model.json").write_text(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    with pytest.raises(registry.ModelError):
        registry.load_model("m-test", tmp_path / "models")


def _save_model(root, model_id: str, adopted: bool, created: str):
    data = build_dataset(PANEL, CFG)
    model = RidgeModel(CFG.features, CFG.ridge_alpha).fit(RidgeModel.trainable(data, CFG.features))
    meta = {"created_at": created, "adopted": adopted, "trained_until": "2025-11-21", "features": CFG.features}
    registry.save_model(model_id, model, meta, root)
    return model


def test_latest_adopted(tmp_path):
    _save_model(tmp_path, "a1", True, "2026-01-01T00:00:00+00:00")
    _save_model(tmp_path, "a2", False, "2026-02-01T00:00:00+00:00")
    assert registry.latest_adopted(tmp_path)["model_id"] == "a1"
    assert registry.latest(tmp_path)["model_id"] == "a2"


def test_latest_scores_rank_and_range(tmp_path):
    model = _save_model(tmp_path, "s1", True, "2026-01-01T00:00:00+00:00")
    scores, asof = latest_scores(model, PANEL, CFG)
    assert asof == PANEL.dates[-1].isoformat()
    assert sorted(v["rank"] for v in scores.values()) == list(range(1, len(SYMBOLS) + 1))
    best = min(scores.values(), key=lambda v: v["rank"])
    assert best["score"] == 1.0 and all(0 <= v["score"] <= 1 for v in scores.values())


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MARKET_DATA_SOURCE", "mock")
    for key in ("KIS_APP_KEY", "KIS_APP_SECRET", "KIS_ACCOUNT_NO"):
        monkeypatch.setenv(key, "")
    import qts.ml.pipeline as P

    monkeypatch.setattr(P, "universe_symbols", lambda: list(SYMBOLS))
    return tmp_path


def test_cli_train_report_and_final_eval_logged(cli_env, capsys):
    from qts.cli import main
    from qts.store import Store

    spec_path = cli_env / "spec.json"
    spec_path.write_text(json.dumps(_spec().model_dump(mode="json")), encoding="utf-8")
    dirs = ["--runs-dir", str(cli_env / "runs"), "--models-dir", str(cli_env / "models")]
    assert main(["ml", "report", str(spec_path), *dirs]) == 0
    assert list((cli_env / "runs").glob("*/ml_compare.md"))
    assert main(["ml", "train", "--spec", str(spec_path), "--model-id", "cli-m", *dirs]) == 0
    assert (cli_env / "models" / "cli-m" / "meta.json").exists()
    assert main(["ml", "train", "--spec", str(spec_path), *dirs]) == 0  # 주기 전 → 건너뜀
    assert len(registry.list_models(cli_env / "models")) == 1
    capsys.readouterr()

    assert main(["ml", "final-eval", "cli-m", *dirs]) == 0
    assert "열람 1회째" in capsys.readouterr().out
    assert main(["ml", "final-eval", "cli-m", *dirs]) == 3  # 1회 원칙: --again 없이 다시 못 연다
    assert main(["ml", "final-eval", "cli-m", "--again", *dirs]) == 0
    store = Store(cli_env / "data" / "qts.db", "local", 10_000_000)
    kinds = [e["kind"] for e in store.events(20)]
    store.close()
    assert kinds.count("ml_final_eval_open") == 2 and kinds.count("ml_final_eval") == 2
    assert registry.final_eval_count("cli-m", cli_env / "models") == 2


# ── 사이클 연결 (§4.9 사이클 로그: ml.score, rank, model_id, trained_until) ─────────

ALL = [s["symbol"] for s in QUANT_STOCKS]
CYCLE_PANEL = mock_panel(ALL, CAL.trading_days("2024-06-03", "2025-06-30"))


class FakeMarket:
    def __init__(self, upto: int = 150):
        self.upto = upto
        self._candles = {sym: CYCLE_PANEL.to_candles(sym) for sym in ALL}

    def daily_candles(self, symbol, period=None, max_age_hours=None):
        return {"candles": self._candles[symbol][: self.upto], "source": "fixture"}


def _cycle(tmp_path, monkeypatch, ml: dict, adopted: bool):
    from qts.engine import cycle as C
    from qts.store import Store
    from qts.strategy.spec import save_approved

    models = tmp_path / "models"
    _save_model(models, "cyc-m", adopted, "2026-01-01T00:00:00+00:00")
    spec = _spec(id="ml-cyc", ml=ml, position_sizing={"max_symbols": 2}, entry="close > 0", exit="close < 0")
    record = {"period": {}, "engine": "qts-1", "metrics": {}, "verdict": {"passed": True, "checks": []}}
    spec, _ = save_approved(spec, record, tmp_path / "strategies")
    monkeypatch.setattr(C, "latest_approved", lambda sid: spec if sid == spec.id else None)
    s = replace(
        SETTINGS,
        data_dir=tmp_path,
        mode="paper",
        broker="mock",
        strategy_id=spec.id,
        risk_cooldown_min=0,
        risk_max_orders_per_day=0,
        risk_daily_loss_limit_pct=0,
    )
    store = Store(tmp_path / "c.db", "u", s.initial_capital)
    cyc = C.Cycle(s, store=store, market=FakeMarket(), broker=None, signal_mode="spec", models_root=models)
    log = cyc.run_cycle(dry_run=True)
    store.close()
    return log, cyc


def test_cycle_logs_ml_fields_and_ranks_buys(tmp_path, monkeypatch):
    log, cyc = _cycle(tmp_path, monkeypatch, {"enabled": True, "use": "rank"}, adopted=True)
    ml = log["settings"]["strategy"]["ml"]
    assert ml["model_id"] == "cyc-m" and ml["adopted"] is True and ml["applied_use"] == "rank"
    sigs = [x for x in log["signals"] if "ml" in x]
    assert len(sigs) == len(SYMBOLS)
    for x in sigs:
        assert set(x["ml"]) >= {"score", "rank", "model_id", "trained_until"}
        assert x["ml"]["model_id"] == "cyc-m" and x["ml"]["trained_until"] == "2025-11-21"
    # 모든 종목이 진입 상태(close > 0) → ML 점수 상위 2개만 매수
    top2 = sorted(sigs, key=lambda x: x["ml"]["rank"])[:2]
    bought = [o.symbol for o in cyc.last_stages["plan"].orders if o.side == "buy"]
    assert bought == [x["symbol"] for x in top2]
    assert any("ML 순위 1/" in r for r in cyc.last_stages["plan"].orders[0].reasons)


def test_cycle_unadopted_model_falls_back_to_off(tmp_path, monkeypatch):
    log, cyc = _cycle(tmp_path, monkeypatch, {"enabled": True, "use": "weight", "model_id": "cyc-m"}, adopted=False)
    ml = log["settings"]["strategy"]["ml"]
    assert ml["adopted"] is False and ml["applied_use"] == "off"
    assert any("채택" in w for w in ml["warnings"])
    # off: 규칙 점수(indicator) 순 → 계수 1 (수량 가중 없음)
    for o in cyc.last_stages["plan"].orders:
        assert not any("ML 수량 계수" in r for r in o.reasons)


def test_cycle_weight_mode_scales_quantity(tmp_path, monkeypatch):
    log, cyc = _cycle(tmp_path, monkeypatch, {"enabled": True, "use": "weight"}, adopted=True)
    assert log["settings"]["strategy"]["ml"]["applied_use"] == "weight"
    s = cyc.settings
    for o in cyc.last_stages["plan"].orders:
        w = float(next(r for r in o.reasons if "ML 수량 계수" in r).split()[-1])
        assert o.qty == max(1, int(int(s.per_trade_budget * s.buy_ratio / o.price) * w))


def test_adoption_requires_nonoverlap_t():
    """2026-12 결정: 겹침 없는 t ≥ 2 — IC 평균·양수 비율만 넘는 잡음은 불채택."""
    ev = {"ic": {"ic_mean": 0.03, "ic_positive_ratio": 0.6, "t_stat_nonoverlap": 1.4}}
    cfg = replace(CFG, adoption={**CFG.adoption, "require_sharpe_improvement": False})
    v = judge_adoption(ev, None, cfg)
    t = next(c for c in v["checks"] if c["name"] == "t_nonoverlap")
    assert t["ok"] is False and v["adopted"] is False
    ev["ic"]["t_stat_nonoverlap"] = 2.1
    assert judge_adoption(ev, None, cfg)["adopted"] is True


def test_backtest_window_drops_late_listed_symbol_when_longer():
    from qts.calendar import KrxCalendar

    cal = KrxCalendar({}, [2025])
    p = mock_panel(SYMBOLS[:4], CAL.trading_days("2024-06-03", "2025-06-30"))
    p.close.loc[: pd.Timestamp("2025-04-30"), SYMBOLS[3]] = np.nan  # 5월 상장 종목
    a, b, syms, notes = backtest_window(p, cal, SYMBOLS[:4], "2025-01-02", "2025-06-30")
    assert syms == SYMBOLS[:3] and a == pd.Timestamp("2025-01-02").date()
    assert any("중간 상장" in n for n in notes)
