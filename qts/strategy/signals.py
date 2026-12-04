"""(구) 지표 점수·local-py 스펙 → **상태 신호**(보유해야 하는가 0/1) 증분 계산 (PRD F-S5, 결함 #3).

local-py 백테스트는 봉마다 `quant_indicators(candles[:i+1])` 를 다시 불러 O(n²) 였다. 여기서는 지표 시계열을
한 번만 계산하고 `generate_signal(at=t)` 로 각 시점을 판정한다. 지표가 모두 접두사 불변이므로 결과는
봉마다 다시 계산한 값과 같다(tests/test_signals.py 가 원본 경로와 대조).

이벤트 → 상태 변환: 매수 계열 action 이면 1, 매도 계열이면 0, 관망이면 직전 상태 유지.
신호는 t일 종가로 확정되며, 체결은 엔진이 t+1 거래일 시가에 한다.
"""

from __future__ import annotations

import pandas as pd

from ..features.indicators import calc_bollinger, calc_rsi, calc_sma, generate_signal
from .legacy import apply_to_signal

MIN_BARS = 20  # quant_indicators 가 시그널을 내는 최소 봉 수
RULE_LOOKBACK = 100  # quant_indicators 가 규칙 평가에 넘기는 종가 개수(closes[-100:])
BUY_ACTIONS = ("강력 매수", "매수")
SELL_ACTIONS = ("강력 매도", "매도")


def symbol_signals(closes: list[float], spec: dict | None = None) -> tuple[list[int], list[float | None]]:
    """한 종목 종가 → (상태 0/1, 점수). 점수는 지표 원점수(대략 −8~+8), 시그널 전 구간은 None."""
    n = len(closes)
    rsi = calc_rsi(closes)
    ma5 = calc_sma(closes, 5)
    ma20 = calc_sma(closes, 20)
    ma60 = calc_sma(closes, 60)
    bb_upper, _, bb_lower = calc_bollinger(closes)
    states: list[int] = [0] * n
    scores: list[float | None] = [None] * n
    held = 0
    for t in range(n):
        if t + 1 >= MIN_BARS:
            sig = generate_signal(closes, rsi, ma5, ma20, ma60, bb_upper, bb_lower, at=t)
            if spec:
                window = closes[max(0, t + 1 - RULE_LOOKBACK) : t + 1]
                sig = apply_to_signal(sig, spec, None, {"closes": window})
            action = sig.get("action", "관망")
            if action in BUY_ACTIONS:
                held = 1
            elif action in SELL_ACTIONS:
                held = 0
            scores[t] = float(sig.get("score", 0) or 0)
        states[t] = held
    return states, scores


def build_signals(close: pd.DataFrame, spec: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """종가 표(날짜 × 종목) → (상태 신호 표, 점수 표). 종목별로 결측 행을 빼고 계산한 뒤 원래 날짜에 맞춘다.

    상장 전처럼 종가가 없는 날은 상태 0, 점수 NaN. 계산 구간 안의 결측은 엔진이 DataMissingError 로 막는다.
    """
    states, scores = {}, {}
    for symbol in close.columns:
        series = close[symbol].dropna()
        st, sc = symbol_signals([float(v) for v in series.to_numpy()], spec)
        states[symbol] = pd.Series(st, index=series.index, dtype="int64")
        scores[symbol] = pd.Series(sc, index=series.index, dtype="float64")
    state_df = pd.DataFrame(states, index=close.index).reindex(columns=close.columns).fillna(0).astype("int64")
    score_df = pd.DataFrame(scores, index=close.index).reindex(columns=close.columns)
    return state_df, score_df
