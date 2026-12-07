# 출처: lumina-invest app/services/xai.py @ 3459717 (FEATURE_META 한글 라벨·해석 문구, 기여 절댓값 순)
# 변경: 피처 이름·척도를 qts.ml.features 14개에 맞춤(종가/MA 비율 → 괴리, RSI 0~1, MACD·ATR 은 종가 대비 %).
#       LightGBM 전용이던 것을 Ridge(계수 × 표준화 피처값)에도 같은 출력 형식으로.
"""예측 근거 (PRD F-M2, §4.9 ml.shap_top) — 모델 종류와 무관하게 같은 형식.

shap_top = [[피처, 기여값, 한글 라벨, 값, 해석 문장], …] 기여 절댓값 상위 5개.
  기여값  pred 와 같은 단위. 모든 피처 기여의 합 + shap_base = pred.
  값      모델 입력(날짜별 단면 z-score)이 아니라 원래 피처 값(사람이 읽는 값).
기여는 '그날 다른 종목과 비교한' 표준화 값에서 나오므로, 값의 해석 문구와 방향이 다를 수 있다.
모델이 왜 그렇게 판단했는지의 설명이지 미래 수익의 보장이 아니다.
"""

from __future__ import annotations

import math

import pandas as pd

TOP_K = 5


def _pct(v: float) -> str:
    return f"{v * 100:+.2f}%"


def _band(lo: float, hi: float, low: str, mid: str, high: str):
    return lambda v: low if v < lo else high if v > hi else mid


# 피처 → (한글 라벨, 값 표시, 해석)
FEATURE_META = {
    "ret_1": ("1일 수익률", _pct, _band(-0.03, 0.03, "단기 급락", "소폭 변동", "단기 급등")),
    "ret_5": ("5일 수익률", _pct, _band(-0.05, 0.05, "1주 약세", "1주 보합", "1주 강세")),
    "ret_20": ("20일 수익률", _pct, _band(-0.08, 0.08, "1개월 하락 추세", "1개월 횡보", "1개월 상승 추세")),
    "ma5_gap": ("5일선 괴리", _pct, _band(-0.01, 0.01, "5일선 아래", "5일선 근접", "5일선 위")),
    "ma20_gap": ("20일선 괴리", _pct, _band(-0.02, 0.02, "20일선 아래", "20일선 근접", "20일선 위")),
    "ma60_gap": ("60일선 괴리", _pct, _band(-0.03, 0.03, "60일선 아래", "60일선 근접", "60일선 위")),
    "rsi14": ("RSI(14)", lambda v: f"{v * 100:.1f}", _band(0.3, 0.7, "과매도 구간", "중립 구간", "과매수 구간")),
    "macd_pct": ("MACD(종가 대비)", _pct, _band(0, 0, "하락 모멘텀", "중립", "상승 모멘텀")),
    "macd_hist_pct": ("MACD 히스토그램(종가 대비)", _pct, _band(0, 0, "모멘텀 약화", "중립", "모멘텀 강화")),
    "bb_pos": ("볼린저 밴드 내 위치", lambda v: f"{v:.2f}", _band(0.2, 0.8, "하단 근접", "밴드 중앙", "상단 근접")),
    "bb_width": ("볼린저 밴드폭", lambda v: f"{v:.3f}", _band(0.06, 0.15, "변동성 수축", "변동성 보통", "변동성 확대")),
    "vol20": ("20일 일변동성", lambda v: f"{v * 100:.2f}%", _band(0.015, 0.035, "변동성 낮음", "변동성 보통", "변동성 높음")),
    "volume_ratio": ("거래량/20일 평균", lambda v: f"{v:.2f}배", _band(0.6, 1.8, "거래량 감소", "거래량 평균 수준", "거래량 급증")),
    "atr_pct": ("ATR(14, 종가 대비)", lambda v: f"{v * 100:.2f}%", _band(0.02, 0.05, "일중 변동 작음", "일중 변동 보통", "일중 변동 큼")),
}  # fmt: skip


def method_name(model) -> str:
    return "treeshap" if model.to_dict()["type"] == "lgbm" else "linear"


def sentence(feature: str, value: float | None, contribution: float) -> tuple[str, str]:
    """(한글 라벨, 해석 문장)."""
    label, fmt, interp = FEATURE_META.get(feature, (feature, lambda v: f"{v:.4f}", lambda v: ""))
    effect = "예측을 높임" if contribution > 0 else "예측을 낮춤" if contribution < 0 else "영향 없음"
    if value is None:
        return label, f"{label} → {effect}"
    note = interp(value)
    return label, f"{label} {fmt(value)}" + (f"({note})" if note else "") + f" → {effect}"


def explain(model, rows: pd.DataFrame, raw: pd.DataFrame, top_k: int = TOP_K) -> dict[str, dict]:
    """종목 → {shap_top, shap_base, shap_method}. rows = prepare() 한 모델 입력, raw = 같은 인덱스의 원래 피처 값."""
    contrib, base = model.contributions(rows)
    method = method_name(model)
    out: dict[str, dict] = {}
    for idx, symbol in rows["symbol"].items():
        c = contrib.loc[idx]
        if c.isna().any():
            continue
        top = []
        for feature in sorted(c.index, key=lambda f: -abs(c[f]))[:top_k]:
            v = float(raw.at[idx, feature])
            value = None if math.isnan(v) else round(v, 6)
            label, text = sentence(feature, value, float(c[feature]))
            top.append([feature, round(float(c[feature]), 8), label, value, text])
        out[symbol] = {"shap_top": top, "shap_base": round(float(base.loc[idx]), 8), "shap_method": method}
    return out


__all__ = ["FEATURE_META", "TOP_K", "explain", "method_name", "sentence"]
