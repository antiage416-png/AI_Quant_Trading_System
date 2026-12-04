"""접두사 불변 테스트 (PRD F-V1) — 연습 레포 day47 check_prefix 를 등록부 형태로 옮겼다.

새 지표·DSL 함수·ML 피처를 추가하면 아래 REGISTRY 에 (이름, 입력 만드는 함수, 계산 함수) 를 등록한다.
일부러 미래 값을 쓰는 함수(shift(-1))가 실제로 잡히는지도 함께 검사한다.
"""

from __future__ import annotations

import pandas as pd
import pytest

from qts import strategy
from qts.calendar import KrxCalendar
from qts.data.market_data import mock_candles
from qts.data.panel import mock_panel
from qts.features import formula, indicators
from qts.ml import features as ml_features
from qts.ml.model import prepare as ml_prepare
from qts.strategy import aggressive
from qts.strategy import signal as spec_signal
from qts.strategy.signals import build_signals, symbol_signals
from qts.strategy.spec import SPEC_ROOT, load_spec
from qts.validation.prefix import find_changed_prefixes


def _closes(n: int = 120) -> list[float]:
    return [float(c["close"]) for c in mock_candles("005930.KS", "1y", "1d")["candles"][:n]]


# ── day47 예제(이동평균 교차 신호, pandas) ──────────────────────────────
def day47_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2025-03-04", periods=35).strftime("%Y-%m-%d"),
            "close": [100] * 20 + [120] * 5 + [80] * 5 + [130] * 5,
        }
    )


def ma_cross_signals(prices: pd.DataFrame) -> pd.DataFrame:
    """day47 calculate_signals: MA5/MA20 교차 신호 + 다음 날 시가 판단용 전날 신호."""
    table = prices[["date", "close"]].copy().reset_index(drop=True)
    table["close"] = pd.to_numeric(table["close"], errors="raise")
    table["ma_5"] = table["close"].rolling(5, min_periods=5).mean()
    table["ma_20"] = table["close"].rolling(20, min_periods=20).mean()
    p5, p20 = table["ma_5"].shift(1), table["ma_20"].shift(1)
    valid = table["ma_5"].notna() & table["ma_20"].notna() & p5.notna() & p20.notna()
    table["close_signal"] = "none"
    table.loc[valid & (p5 <= p20) & (table["ma_5"] > table["ma_20"]), "close_signal"] = "golden_cross"
    table.loc[valid & (p5 >= p20) & (table["ma_5"] < table["ma_20"]), "close_signal"] = "dead_cross"
    table["previous_signal"] = table["close_signal"].shift(1, fill_value="none")
    return table


def ma_cross_with_future(prices: pd.DataFrame) -> pd.DataFrame:
    """일부러 잘못 만든 대조 함수 — 다음 행 신호를 오늘로 끌어온다."""
    table = ma_cross_signals(prices)
    table["close_signal"] = table["close_signal"].shift(-1, fill_value="none")
    table["previous_signal"] = table["close_signal"].shift(1, fill_value="none")
    return table


def sma_with_future(closes: list[float]) -> list[float | None]:
    """일부러 잘못 만든 리스트 지표 — 다음 종가를 섞는다."""
    out = indicators.calc_sma(closes, 5)
    return [(v + closes[i + 1]) / 2 if v is not None and i + 1 < len(closes) else v for i, v in enumerate(out)]


def _panel_close() -> pd.DataFrame:
    days = KrxCalendar({}, [2025]).trading_days("2025-01-01", "2025-07-31")
    return mock_panel(["005930.KS", "000660.KS", "058470.KQ"], days).close


def _generate_signal_series(closes: list[float]) -> list:
    """generate_signal(at=t) 을 모든 시점에 적용한 (점수, action) 열."""
    rsi = indicators.calc_rsi(closes)
    ma5, ma20, ma60 = (indicators.calc_sma(closes, w) for w in (5, 20, 60))
    up, _, lo = indicators.calc_bollinger(closes)
    out = []
    for t in range(len(closes)):
        if t < 19:
            out.append(None)
            continue
        sig = indicators.generate_signal(closes, rsi, ma5, ma20, ma60, up, lo, at=t)
        out.append((sig["score"], sig["action"]))
    return out


def _intraday_scores(closes: list[float]) -> list:
    """공격 모드 분봉 점수(마지막 봉만 내는 함수)를 각 시점까지의 입력으로 다시 계산한 열."""
    return [aggressive.score_intraday(closes[: t + 1], [1_000] * (t + 1))["score"] for t in range(len(closes))]


def _spec_states(spec_id):
    spec = strategy.load(spec_id)
    return lambda c: symbol_signals(c, spec)


# ── formula DSL 함수 (M2): 함수마다 대표 산식 하나. 새 DSL 함수는 여기에 추가 ─────────
def _ohlcv(n: int = 150) -> pd.DataFrame:
    days = KrxCalendar({}, [2025]).trading_days("2025-01-01", "2025-12-31")[:n]
    p = mock_panel(["005930.KS"], days)
    return formula.frame_from_panel(p, "005930.KS")


DSL_EXPRS = {
    "sma": "sma(close, 10)",
    "ema": "ema(close, 10)",
    "rsi": "rsi(close, 14)",
    "macd": "macd(close)",
    "macd_signal": "macd_signal(close, 12, 26, 9)",
    "macd_hist": "macd_hist(close)",
    "bb_upper": "bb_upper(close, 20, 2)",
    "bb_mid": "bb_mid(close, 20)",
    "bb_lower": "bb_lower(close, n=20, k=2.5)",
    "atr": "atr(14)",
    "std": "std(close, 20)",
    "highest": "highest(high, 20)",
    "lowest": "lowest(low, 20)",
    "sum": "sum(volume, 5)",
    "mean": "mean(close, 5)",
    "shift": "shift(close, 3)",
    "change": "change(close, 2)",
    "pct_change": "pct_change(close, 5)",
    "zscore": "zscore(close, 20)",
    "normalize": "normalize(volume, 20)",
    "rank": "rank(close, 20)",
    "crossover": "crossover(ema(close, 5), ema(close, 20))",
    "crossunder": "crossunder(ema(close, 5), ema(close, 20))",
    "where": "where(rsi(close) < 50, 1, -1)",
    "abs": "abs(change(close))",
    "log": "log(close)",
    "sqrt": "sqrt(volume)",
    "sign": "sign(change(close))",
    "clip": "clip(zscore(close, 20), -1, 1)",
    "max": "max(open, close)",
    "min": "min(open, close)",
    "nz": "nz(shift(close, 1), 0)",
    "typical": "typical()",
    "vwap": "vwap(20)",
    "obv": "obv()",
    "barssince": "barssince(crossover(ema(close, 5), ema(close, 20)))",
}
DRAFT_IDS = sorted(p.stem for p in (SPEC_ROOT / "drafts").glob("*.json"))


def _dsl(expr: str):
    return lambda df: formula.Evaluator(df).eval(expr)


def _draft_states(spec_id: str):
    spec = load_spec(SPEC_ROOT / "drafts" / f"{spec_id}.json")

    def calc(df):
        sig = spec_signal.symbol_signals(df, spec)
        return pd.DataFrame({"entry": sig.entry, "exit": sig.exit, "state": sig.state, "score": sig.score})

    return calc


def test_dsl_registry_covers_all_functions():
    """DSL 함수를 추가했는데 등록부에 없으면 실패한다(PRD F-V1)."""
    assert set(DSL_EXPRS) == set(formula.FUNCTION_NAMES)
    for name, expr in DSL_EXPRS.items():
        assert name in formula.referenced_names(expr)[1]


# ── ML 피처 (M3, PRD F-M1) ─────────────────────────────────────────────
ML_SYMBOLS = ["005930.KS", "000660.KS", "035420.KS", "051910.KS", "006400.KS", "035720.KS"]


def _ml_feature(name: str):
    return lambda df: ml_features.FEATURES[name](df)


def _ml_panel_wide(n: int = 150) -> pd.DataFrame:
    """날짜 행 × (필드, 종목) 열 — 앞 N행 = 앞 N일 패널."""
    days = KrxCalendar({}, [2025]).trading_days("2025-01-01", "2025-12-31")[:n]
    p = mock_panel(ML_SYMBOLS, days)
    return pd.concat({f: getattr(p, f) for f in ("open", "high", "low", "close", "volume")}, axis=1)


def _ml_cross_section(wide: pd.DataFrame) -> pd.DataFrame:
    """패널 → 피처 → 날짜별 단면 z-score(pooled 입력). 라벨(미래)은 빼고 날짜 행으로 되돌린다."""
    from qts.data.panel import PricePanel

    panel = PricePanel(**{f: wide[f] for f in ("open", "high", "low", "close", "volume")})
    names = list(ml_features.DEFAULT_FEATURES)
    data = ml_prepare(ml_features.panel_dataset(panel, names, 5), names, "pooled")
    return data.pivot(index="date", columns="symbol", values=names)


def test_ml_registry_covers_all_features():
    """ML 피처를 추가했는데 등록부에 없으면 실패한다(PRD F-V1)."""
    registered = {r[0].removeprefix("ml.features.") for r in REGISTRY if r[0].startswith("ml.features.")}
    assert registered == set(ml_features.FEATURES)


def test_ml_label_is_future_by_design():
    """라벨은 미래 수익률이므로 접두사 불변이 아니어야 한다(검사기가 실제로 잡는지 확인)."""
    calc = lambda df: ml_features.forward_return(df, 5)[0]  # noqa: E731
    assert find_changed_prefixes(_ohlcv(), calc, list(range(20, 150)))


# ── 등록부: 지표·신호 함수 전부. 새 지표·DSL 함수·피처는 여기에 추가한다 ─────────
REGISTRY = [
    ("features.calc_sma(5)", _closes, lambda c: indicators.calc_sma(c, 5)),
    ("features.calc_sma(20)", _closes, lambda c: indicators.calc_sma(c, 20)),
    ("features.calc_sma(60)", _closes, lambda c: indicators.calc_sma(c, 60)),
    ("features.calc_rsi(14)", _closes, indicators.calc_rsi),
    ("features.calc_bollinger(20,2)", _closes, indicators.calc_bollinger),
    ("features.generate_signal(at=t)", _closes, _generate_signal_series),
    ("strategy.aggressive.score_intraday", lambda: _closes(60), _intraday_scores),
    ("strategy.signals.symbol_signals(기본)", _closes, symbol_signals),
    *[(f"strategy.signals.symbol_signals({sid})", _closes, _spec_states(sid)) for sid in strategy.available()],
    ("strategy.signals.build_signals(패널)", _panel_close, lambda df: pd.concat(build_signals(df), axis=1)),
    ("day47.ma_cross_signals", day47_prices, ma_cross_signals),
    *[(f"formula.{name}: {expr}", _ohlcv, _dsl(expr)) for name, expr in DSL_EXPRS.items()],
    *[(f"strategy.signal.symbol_signals(drafts/{sid})", _ohlcv, _draft_states(sid)) for sid in DRAFT_IDS],
    *[(f"ml.features.{name}", _ohlcv, _ml_feature(name)) for name in ml_features.FEATURES],
    ("ml.pipeline 단면 z-score(패널)", _ml_panel_wide, _ml_cross_section),
]


@pytest.mark.parametrize("name,make_input,calculator", REGISTRY, ids=[r[0] for r in REGISTRY])
def test_prefix_invariant(name, make_input, calculator):
    data = make_input()
    before = data.copy() if isinstance(data, pd.DataFrame) else list(data)
    cut_points = list(range(1, len(data)))
    assert find_changed_prefixes(data, calculator, cut_points) == [], name
    if isinstance(data, pd.DataFrame):
        pd.testing.assert_frame_equal(data, before)
    else:
        assert data == before


def test_day47_example_has_real_signals():
    full = ma_cross_signals(day47_prices())
    signals = full.loc[full["close_signal"].ne("none"), "close_signal"].to_dict()
    assert signals == {20: "golden_cross", 27: "dead_cross", 32: "golden_cross"}
    assert full["ma_5"].isna().sum() == 4 and full["ma_20"].isna().sum() == 19
    assert full["previous_signal"].iloc[21] == "golden_cross"


def rsi_with_shift(closes: list[float]) -> list:
    """일부러 잘못 만든 지표 — RSI 를 pandas shift(-1) 로 하루 앞당긴다."""
    return pd.Series(indicators.calc_rsi(closes), dtype="float64").shift(-1).tolist()


@pytest.mark.parametrize(
    "make_input,calculator",
    [
        (day47_prices, ma_cross_with_future),
        (_closes, sma_with_future),
        (_closes, rsi_with_shift),
        (_ohlcv, lambda df: formula.Evaluator(df).series("sma(close, 5)").shift(-1)),
    ],
    ids=["day47.shift(-1)", "list.future_close", "rsi.shift(-1)", "dsl.sma.shift(-1)"],
)
def test_future_leak_is_detected(make_input, calculator):
    data = make_input()
    changed = find_changed_prefixes(data, calculator, list(range(20, len(data))))
    assert changed, "미래 값을 쓰는 함수가 통과하면 안 된다"


def test_bad_cut_points():
    with pytest.raises(ValueError):
        find_changed_prefixes([1.0, 2.0], lambda c: c, [2])
