# 출처: lumina-invest tests/test_formula.py @ 3459717 (+ tests/conftest.py make_candles)
# 변경: compute() 대신 Evaluator·상태 신호로 확인(백테스트는 qts 엔진 테스트가 담당), 정의 checksum 인자 형식,
#       Pine 의 ta.stdev(…, false). 아래 '새 테스트' 절은 M2 에서 추가.
"""formula DSL: 안전성 · causal(룩어헤드 차단) · 계산 · 정의 checksum · Pine 생성."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qts.features import formula as fx
from qts.features.formula import pine
from qts.strategy.signal import state_series


def make_candles_df(n: int = 300, seed: int = 42, start: float = 10_000.0) -> pd.DataFrame:
    """lumina tests/conftest.make_candles 와 같은 과정(정규분포 수익률 랜덤워크)을 OHLCV 표로."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.015, n)
    close = start * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    vol = rng.integers(100_000, 1_000_000, n).astype(float)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def _eval(expr, params=None, n=120):
    return fx.Evaluator(make_candles_df(n), params).eval(expr)


# ── 원본 테스트 ──


def test_blocked_constructs():
    for bad in [
        "__import__('os')",
        "close.mean()",
        "[1,2]",
        "lambda x: x",
        "open(1)",
        "shift(close, 0)",
        "shift(close, -1)",
        "'abc'",
        "close ** 50",
        "unknown_fn(close)",
        "foo + 1",
    ]:
        with pytest.raises(fx.FormulaError):
            _eval(bad)


def test_validate_reports_names_and_checksum():
    info = fx.validate_definition(
        {"indicator": "zscore(close, n)", "entry": "zscore(close, n) < -2", "exit": "zscore(close, n) > 0"}, {"n": 20}
    )
    assert info["ok"] and "zscore" in info["functions"] and "n" in info["variables"] and len(info["checksum"]) == 16
    with pytest.raises(fx.FormulaError):
        fx.validate_definition({"indicator": "zscore(close, n)"}, {}, required=("indicator",))  # n 미정의
    with pytest.raises(fx.FormulaError):
        fx.validate_definition({"indicator": "sma(close, 20)"}, {"close": 1}, required=())  # 예약어 충돌


def test_checksum_changes_only_with_definition():
    a = fx.definition_checksum({"i": "sma(close, 20)", "b": ""}, {"n": 5})
    b = fx.definition_checksum({"i": "sma(close, 20) ", "b": None}, {"n": 5.0})  # 공백/None/float 동일 취급
    c = fx.definition_checksum({"i": "sma(close, 20)", "b": ""}, {"n": 6})
    assert a == b != c


def test_compute_is_causal():
    """마지막 봉을 바꿔도 이전 봉의 지표·상태 신호는 변하지 않는다."""
    df = make_candles_df(300)
    tampered = df.copy()
    tampered.iloc[-1, tampered.columns.get_loc("close")] *= 1.5
    out = []
    for d in (df, tampered):
        ev = fx.Evaluator(d)
        ind = ev.series("zscore(close, 20)")
        st = state_series(
            ev.condition("crossover(ema(close,5), ema(close,20))"),
            ev.condition("crossunder(ema(close,5), ema(close,20))"),
        )
        out.append((ind, st))
    pd.testing.assert_series_equal(out[0][0].iloc[:-1], out[1][0].iloc[:-1])
    pd.testing.assert_series_equal(out[0][1].iloc[:-1], out[1][1].iloc[:-1])


def test_where_and_params_and_templates_run():
    df = make_candles_df(400)
    for t in fx.TEMPLATES:
        ev = fx.Evaluator(df, t["params"])
        assert ev.series(t["indicator"]).notna().any()
        ev.condition(t["entry"])
        ev.condition(t["exit"])
    v = fx.Evaluator(make_candles_df(150)).series("where(rsi(close) < 30, 1, 0) + nz(shift(close, 1) / close - 1)")
    assert not np.isnan(v.iloc[-1])


def test_code_generation():
    code = fx.to_pine(
        "Test", "zscore(close, n)", "crossover(ema(close,5), ema(close,20))", "rsi(close,14) > 70", {"n": 20}
    )
    assert "//@version=6" in code and "ta.crossover(ta.ema(close, 5), ta.ema(close, 20))" in code
    assert 'input.int(20, "n")' in code


def test_negative_shift_rejected_at_validation():
    for bad in ("shift(close, -1)", "shift(close, 0)"):
        with pytest.raises(fx.FormulaError):
            fx.validate_definition({"x": bad}, required=())
    assert fx.validate_definition({"x": "shift(close, 1)"}, required=())["ok"]


def test_pine_no_double_prefix():
    code = fx.to_pine("Z", "zscore(close, n)", None, None, {"n": 20})
    assert "ta.ta." not in code and "ta.sma(close, n)" in code


def test_pine_v6_syntax_pitfalls():
    code = fx.to_pine(
        "Edge",
        "sqrt(std(close, 20) ** 2) + obv() / 1000 + pi",
        "30 < rsi(close, 14) < 70",
        "where(True, close, shift(sma(close, 5), 3)) > close",
        {},
    )
    assert "**" not in code and "^" not in code and "math.pow(ta.stdev(close, 20, false), 2)" in code
    assert "ta.obv /" in code and "ta.obv(" not in code
    assert "math.pi" in code and "True" not in code and "true ?" in code
    assert "(ta.sma(close, 5))[3]" in code
    assert "((30 < ta.rsi(close, 14)) and (ta.rsi(close, 14) < 70))" in code


def test_pine_casts_numeric_signal_to_bool():
    code = fx.to_pine("B", "close", "barssince(close > open)", "crossunder(close, open)", {})
    assert "buy_signal  = bool(ta.barssince((close > open)))" in code
    assert "sell_signal = ta.crossunder(close, open)" in code


def test_pine_param_input_types():
    code = fx.to_pine("BB", "zscore(close, n)", "close < bb_lower(close, n, k)", None, {"n": 20, "k": 2.0})
    assert 'n = input.int(20, "n")' in code and 'k = input.float(2.0, "k")' in code
    assert "ta.sma(close, int((n * 2)))" in fx.to_pine("E", "sma(close, n * 2)", None, None, {"n": 10})
    assert "ta.sma(close, n)" in fx.to_pine("E", "sma(close, n)", None, None, {"n": 10})


def test_pine_rejects_nested_history_operator():
    assert "(close)[3]" in fx.to_pine("S", "shift(close, 3)", None, None, {})
    with pytest.raises(fx.FormulaError, match="중첩"):
        fx.to_pine("S", "shift(shift(close, 1), 2)", None, None, {})
    with pytest.raises(fx.FormulaError, match="중첩"):
        fx.to_pine("S", "pct_change(shift(close, 1))", None, None, {})


def test_pine_rejects_unconvertible_function():
    with pytest.raises(fx.FormulaError):
        pine.expr_to_pine(fx.parse_expr("nope(close)"))


# ── 새 테스트 (M2) ──


@pytest.mark.parametrize(
    "bad",
    [
        "close.shift(-1)",  # 속성 접근
        "close.rolling(5).mean()",
        "close.__class__",  # 속성(Attribute 노드)
        "shift(close, -1)",
        "shift(close, n=-1)",  # 키워드 음수
        "shift(close, n=0)",
        "shift(close, 0 - 1)",  # 상수식
        "shift(close, -(1))",
        "shift(close, 1 - 2)",
        "shift(close, 0.5)",  # 정수 아님
        "ml_score > 0",  # 예약어(2차 확장점)
        "close[1]",  # 첨자
        "f(**{'n': -1})",
        "(lambda: 1)()",
    ],
)
def test_forbidden_syntax_rejected(bad):
    with pytest.raises(fx.FormulaError):
        fx.validate_definition({"x": bad}, required=())
    with pytest.raises(fx.FormulaError):
        _eval(bad)


@pytest.mark.parametrize("params", [{"k": -1}, {"k": 0}, {"k": 0.5}])
def test_negative_shift_via_params_rejected(params):
    """params 로 음수 기간을 넣어 파싱 검사를 우회하는 경우: 정의 검사와 실행 둘 다 거부."""
    for expr in ("shift(close, k)", "shift(close, n=k)", "shift(close, k * 1)", "pct_change(close, k)"):
        with pytest.raises(fx.FormulaError):
            fx.validate_definition({"x": expr}, params, required=())
        with pytest.raises(fx.FormulaError):
            _eval(expr, params)


def test_param_named_like_reserved_rejected():
    for name in ("ml_score", "close", "sma", "pi"):
        with pytest.raises(fx.FormulaError):
            fx.check_params({name: 1})


def test_limits():
    with pytest.raises(fx.FormulaError, match="너무 깁니다"):
        fx.parse_expr("close + " * 300 + "close")
    deep = "+".join(["close"] * 250)  # 노드 수 > 400
    with pytest.raises(fx.FormulaError, match="복잡"):
        fx.parse_expr(deep)


def test_nan_condition_is_false():
    """조건 자리의 NaN(워밍업)은 False — 원본은 NaN.astype(bool)=True 라 where/not 이 참으로 새었다."""
    ev = fx.Evaluator(make_candles_df(50))
    w = ev.series("where(sma(close, 30), 1, 0)")  # 30봉 전은 sma NaN
    assert (w.iloc[:29] == 0).all() and (w.iloc[29:] == 1).all()
    assert not ev.condition("not sma(close, 30)").iloc[29:].any()
    assert ev.condition("not sma(close, 30)").iloc[:29].all()


def test_function_count_and_names():
    """원본 make_functions 는 36개(PRD F-S1 은 37개로 적음 — 보고서에 기록)."""
    assert len(fx.FUNCTION_NAMES) == 36
    assert set(pine.SPEC) == set(fx.FUNCTION_NAMES)


def test_wilder_rsi_matches_legacy_indicator():
    """DSL rsi 는 Wilder 평활 — 구 local-py calc_rsi(Wilder, 소수 2자리)와 반올림 오차 안에서 같다."""
    from qts.features.indicators import calc_rsi

    df = make_candles_df(300)
    dsl = fx.Evaluator(df).series("rsi(close, 14)")
    legacy = calc_rsi(list(df["close"]))
    for i in range(15, 300):
        assert abs(dsl.iloc[i] - legacy[i]) <= 0.006


def test_state_signal_exit_priority():
    entry = pd.Series([True, True, False, True, False])
    exit_ = pd.Series([False, True, False, False, True])
    assert list(state_series(entry, exit_)) == [1, 0, 0, 1, 0]


def test_lookback_bars():
    from qts.features.formula.core import lookback_bars

    assert lookback_bars("close > 0") == 0
    assert lookback_bars("sma(close, 20)") == 20
    assert lookback_bars("highest(shift(close, 1), n)", {"n": 20}) == 21  # 중첩은 더한다
    assert lookback_bars("rsi(close, 14) < 35 and close > sma(close, 200)") == 200
    assert lookback_bars("rsi(close)") == 42  # 지수 평활은 기간 × 3
    assert lookback_bars("shift(close, sma(close, 2))") >= 500  # 정적으로 모르면 상한
