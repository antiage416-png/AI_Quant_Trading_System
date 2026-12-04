# 출처: lumina-invest app/services/formula.py @ 3459717 (TEMPLATES 4종)
# 변경: buy_expr/sell_expr → entry/exit 이름, 템플릿 id 추가. 산식·params 는 원본 그대로.
"""formula 템플릿 4종. strategies/drafts/tpl-*.json 스펙의 원천."""

from __future__ import annotations

TEMPLATES: list[dict] = [
    {
        "id": "tpl-zscore-revert",
        "name": "Z-Score 평균회귀",
        "indicator": "zscore(close, n)",
        "entry": "zscore(close, n) < -2",
        "exit": "zscore(close, n) > 0",
        "params": {"n": 20},
        "description": "20일 z-score 가 -2 아래로 과매도되면 매수, 평균(0) 복귀 시 매도",
    },
    {
        "id": "tpl-volume-breakout",
        "name": "거래량 확인 돌파",
        "indicator": "close / highest(shift(close, 1), n) - 1",
        "entry": "close > highest(shift(close, 1), n) and volume > sma(volume, n) * 1.5",
        "exit": "close < lowest(shift(close, 1), m)",
        "params": {"n": 20, "m": 10},
        "description": "20일 신고가를 평균 1.5배 거래량으로 돌파하면 매수, 10일 신저가 이탈 시 매도",
    },
    {
        "id": "tpl-rsi-trend",
        "name": "RSI+추세 필터",
        "indicator": "rsi(close, 14)",
        "entry": "rsi(close, 14) < 35 and close > sma(close, 200)",
        "exit": "rsi(close, 14) > 70",
        "params": {},
        "description": "장기 상승 추세(200일선 위)에서만 RSI 과매도 매수",
    },
    {
        "id": "tpl-volnorm-momentum",
        "name": "변동성 정규화 모멘텀",
        "indicator": "clip(pct_change(close, 20) / (std(pct_change(close, 1), 20) * sqrt(20)), -3, 3)",
        "entry": "clip(pct_change(close, 20) / (std(pct_change(close, 1), 20) * sqrt(20)), -3, 3) > 1",
        "exit": "pct_change(close, 20) < 0",
        "params": {},
        "description": "20일 수익률을 변동성으로 나눈 정규화 모멘텀이 1 이상이면 매수",
    },
]
