# 출처: lumina-invest app/services/ml_symbol_score.py(_features 9개) · app/services/quant_pipeline.py(feature_engineer 12개)
#       · sagemaker/train.py(build_features) @ 3459717
# 변경: ① 가격 수준 피처 제거 — MACD·히스토그램·ATR 을 종가 대비 비율(%)로 바꿈(원본은 원화 단위 그대로라 종목·시기마다
#       척도가 달라 비정상). MA 비율은 c/ma − 1(괴리)로. ② RSI 를 Wilder 평활로(원본 SMA 방식, sagemaker 도 단순평균).
#       ③ 원본의 ffill/bfill(bfill = 미래 값으로 앞을 채움) 제거 — 종가가 있는 행만 쓴다. ④ 라벨은 별도 함수로 분리하고
#       미래 수익률이 없는 마지막 h행은 NaN(학습 제외). 원본 quant_pipeline 은 target 을 0 으로 채워 마지막 5행이 '관망'
#       라벨로 학습에 들어갔다. ⑤ 지표 계산은 qts.features.formula.ta(DSL 과 같은 정의)를 쓴다.
"""ML 피처·라벨 (PRD F-M1, F-M3).

피처는 모두 **t일 종가까지의 자료만** 쓰는 비율·정규화 값이다(가격 수준 금지). 각 피처는 접두사 불변 테스트
(tests/test_prefix_invariance.py)에 등록되어 있다. 새 피처를 FEATURES 에 넣으면 그 테스트가 자동으로 검사한다.

긴 표(long) 형식: 행 = (date, symbol), 열 = 피처…, label, label_end.
  label      = close[t+h] / close[t] − 1 (그 종목의 h번째 다음 행). 없으면 NaN → 학습에서 제거.
  label_end  = 라벨에 쓴 마지막 날짜(t+h 행의 날짜). purge 판정에 쓴다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from ..data.panel import PricePanel
from ..features.formula import frame_from_panel, ta

FeatureFn = Callable[[pd.DataFrame], pd.Series]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b != 0)


def _ret(n: int) -> FeatureFn:
    def f(df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        return _safe_div(c, c.shift(n)) - 1

    return f


def _ma_gap(n: int) -> FeatureFn:
    def f(df: pd.DataFrame) -> pd.Series:
        return _safe_div(df["close"], ta.sma(df["close"], n)) - 1

    return f


def _rsi14(df: pd.DataFrame) -> pd.Series:
    return ta.rsi(df["close"], 14) / 100.0


def _macd_pct(df: pd.DataFrame) -> pd.Series:
    line, _sig, _hist = ta.macd(df["close"])
    return _safe_div(line, df["close"])


def _macd_hist_pct(df: pd.DataFrame) -> pd.Series:
    _line, _sig, hist = ta.macd(df["close"])
    return _safe_div(hist, df["close"])


def _bb_pos(df: pd.DataFrame) -> pd.Series:
    up, _mid, lo = ta.bollinger(df["close"], 20, 2.0)
    return _safe_div(df["close"] - lo, up - lo)


def _bb_width(df: pd.DataFrame) -> pd.Series:
    up, mid, lo = ta.bollinger(df["close"], 20, 2.0)
    return _safe_div(up - lo, mid)


def _vol20(df: pd.DataFrame) -> pd.Series:
    return (_safe_div(df["close"], df["close"].shift(1)) - 1).rolling(20).std()


def _volume_ratio(df: pd.DataFrame) -> pd.Series:
    v = df["volume"].astype("float64")
    return _safe_div(v, v.rolling(20).mean())


def _atr_pct(df: pd.DataFrame) -> pd.Series:
    return _safe_div(ta.atr(df["high"], df["low"], df["close"], 14), df["close"])


# 이름 → 계산 함수. 순서가 기본 피처 순서다.
FEATURES: dict[str, FeatureFn] = {
    "ret_1": _ret(1),
    "ret_5": _ret(5),
    "ret_20": _ret(20),
    "ma5_gap": _ma_gap(5),
    "ma20_gap": _ma_gap(20),
    "ma60_gap": _ma_gap(60),
    "rsi14": _rsi14,
    "macd_pct": _macd_pct,
    "macd_hist_pct": _macd_hist_pct,
    "bb_pos": _bb_pos,
    "bb_width": _bb_width,
    "vol20": _vol20,
    "volume_ratio": _volume_ratio,
    "atr_pct": _atr_pct,
}
DEFAULT_FEATURES = tuple(FEATURES)
# 가격 수준(원화 단위) 피처를 막기 위한 이름 검사 — 비율이 아닌 원시 열 이름은 거부한다.
PRICE_LEVEL_NAMES = frozenset({"open", "high", "low", "close", "volume", "macd", "atr", "sma", "ema", "price"})


def resolve_features(names: Iterable[str], registry: dict[str, FeatureFn] | None = None) -> dict[str, FeatureFn]:
    reg = FEATURES if registry is None else registry
    out = {}
    for name in names:
        if name in PRICE_LEVEL_NAMES:
            raise ValueError(f"가격 수준 피처는 쓰지 않습니다(PRD F-M1): {name}")
        if name not in reg:
            raise ValueError(f"알 수 없는 피처: {name} (가능: {sorted(reg)})")
        out[name] = reg[name]
    if not out:
        raise ValueError("피처가 하나도 없습니다.")
    return out


def symbol_features(df: pd.DataFrame, names: Iterable[str] = DEFAULT_FEATURES, registry=None) -> pd.DataFrame:
    """한 종목 OHLCV(시간순, 종가 있는 행만) → 피처 표(같은 인덱스). inf 는 NaN 으로."""
    fns = resolve_features(names, registry)
    out = pd.DataFrame({name: fn(df).astype("float64") for name, fn in fns.items()}, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan)


def forward_return(df: pd.DataFrame, horizon: int) -> tuple[pd.Series, pd.Series]:
    """(label, label_end). 그 종목의 h번째 다음 행 종가 기준. 마지막 h행은 NaN/NaT."""
    if horizon < 1:
        raise ValueError("horizon 은 1 이상")
    c = df["close"]
    label = _safe_div(c.shift(-horizon), c) - 1
    end = pd.Series(df.index, index=df.index).shift(-horizon)
    return label, end


def panel_dataset(
    panel: PricePanel,
    names: Iterable[str] = DEFAULT_FEATURES,
    horizon: int = 5,
    *,
    symbols: Iterable[str] | None = None,
    registry=None,
) -> pd.DataFrame:
    """패널 → 긴 표(date, symbol, 피처…, label, label_end). 종목별로 종가가 있는 행만 계산(추정 채움 없음)."""
    names = list(names)
    frames = []
    for symbol in symbols or panel.symbols:
        df = frame_from_panel(panel, symbol)
        if df.empty:
            continue
        feats = symbol_features(df, names, registry)
        label, end = forward_return(df, horizon)
        feats["label"] = label
        feats["label_end"] = end
        feats.insert(0, "symbol", symbol)
        feats.insert(0, "date", df.index)
        frames.append(feats.reset_index(drop=True))
    if not frames:
        raise ValueError("피처를 계산할 종목 자료가 없습니다.")
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)


def cross_section_zscore(data: pd.DataFrame, columns: list[str], clip: float = 3.0, min_count: int = 3) -> pd.DataFrame:
    """날짜별 단면 표준화(pooled 모델). 그날 값이 있는 종목 min_count 개 미만이면 NaN, 표준편차 0 이면 0.

    같은 날짜의 다른 종목 값만 쓰므로 시간 방향 누수가 없다(접두사 불변).
    """
    out = data.copy()
    g = data.groupby("date", sort=False)[columns]
    mean = g.transform("mean")
    std = g.transform("std", ddof=0)
    count = g.transform("count")
    z = (data[columns] - mean) / std.where(std > 0)
    z = z.mask(std.eq(0) & data[columns].notna(), 0.0)
    z = z.where(count >= min_count)
    out[columns] = z.clip(-clip, clip)
    return out
