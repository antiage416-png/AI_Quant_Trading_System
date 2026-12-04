# 출처: lumina-invest app/services/ta_utils.py @ 3459717 (sma·ema·macd·bollinger 정의)
# 변경: rsi·atr 을 Wilder 평활(RMA, 첫 값 = 단순평균)로 바꿈 — PRD F-M1 "Wilder RSI", F-R1 "ATR 은 Wilder 평활".
#       원본 rsi 는 단순 이동평균(method="sma"), atr 은 TR 의 단순 이동평균이라 Pine ta.rsi/ta.atr(RMA)와 값이 달랐다.
"""DSL 이 쓰는 시계열 지표. 모두 과거 값만 쓰는 causal 연산이며 접두사 불변이다(tests/test_prefix_invariance.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n).mean()


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def rma(x: pd.Series, n: int) -> pd.Series:
    """Wilder 평활(Pine ta.rma). 첫 값 = 처음 n개(연속 유효값) 단순평균, 이후 (prev·(n−1) + x)/n.

    시작 전 결측은 건너뛰고, 시작 후 결측이 오면 그 봉은 NaN 으로 두고 직전 상태를 유지한다.
    """
    values = x.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    prev = None
    run: list[float] = []
    for i, v in enumerate(values):
        if np.isnan(v):
            if prev is None:
                run = []
            continue
        if prev is None:
            run.append(v)
            if len(run) == n:
                prev = sum(run) / n
                out[i] = prev
            continue
        prev = (prev * (n - 1) + v) / n
        out[i] = prev
    return pd.Series(out, index=x.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI (Pine ta.rsi 와 같은 정의). 하락 평균 0 이면 100, 상승 평균 0 이면 0."""
    diff = close.diff()
    up = rma(diff.clip(lower=0).where(diff.notna()), n)
    down = rma((-diff).clip(lower=0).where(diff.notna()), n)
    out = 100 - 100 / (1 + up / down.replace(0, np.nan))
    out = out.mask(down.eq(0) & up.notna(), 100.0)
    out = out.mask(up.eq(0) & down.gt(0), 0.0)
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    std = close.rolling(n).std()  # 표본 표준편차(ddof=1). Pine 내보내기는 ta.stdev(x, n, false) 로 맞춘다
    return mid + k * std, mid, mid - k * std


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1, skipna=False)
    return tr.fillna(high - low)  # 첫 봉은 전일 종가가 없어 고가−저가 (Pine ta.tr 과 같음)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return rma(true_range(high, low, close), n)
