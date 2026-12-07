# 출처: investment-analysis app/src/RiskManager.py var_cvar·portfolio_risk_report,
#       app/src/PortfolioOptimizer.py risk_contributions @ 12f423d
# 변경: 원본 portfolio_risk_report 는 **균등 비중**을 가정해 실제 보유와 무관한 값을 냈다 → 실제 비중(평가액 / 총자산)으로.
#       종목 이름을 전역 TICKERS 에서 읽던 것 제거. 1일 VaR 에 √252 를 곱한 'annual' 값은 의미가 없어 뺐다.
"""포트폴리오 위험 지표 (PRD F-R4) — 실제 비중 기준 Historical VaR/CVaR·HHI·위험 기여도.

가정: 오늘의 비중을 과거 lookback 거래일 동안 유지했다면 매일 얼마를 벌고 잃었을까(현금은 수익률 0).
  var_pct·cvar_pct  총자산 대비 손실 %, **양수 = 손실**. 95%: 20일에 하루꼴로 이보다 더 잃었다
  hhi               보유 종목끼리의 비중(합 1) 제곱합. 1 = 한 종목, 1/n = 균등
  risk_contribution 종목별 변동성 기여 비율(합 1). 음수 = 다른 보유와 반대로 움직여 위험을 줄임
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_OBS = 60


def var_cvar(returns, confidence: float = 0.95) -> tuple[float, float]:
    """(VaR, CVaR) 수익률 단위, 양수 = 손실."""
    r = np.asarray(returns, dtype="float64")
    cut = float(np.percentile(r, (1 - confidence) * 100))
    tail = r[r <= cut]
    return -cut, -float(tail.mean() if len(tail) else cut)


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """종목별 변동성 기여 비율(합 1). 변동성 0 이면 0."""
    total = float(weights @ cov @ weights)
    return weights * (cov @ weights) / total if total > 0 else np.zeros(len(weights))


def portfolio_risk(
    values: dict[str, float], equity: float, closes: pd.DataFrame, *, confidence: float = 0.95, lookback: int = 250
) -> dict:
    """values = 종목별 평가액, closes = 날짜×종목 종가(시간순). 시세가 부족한 종목은 빼고 missing 에 남긴다."""
    held = {s: float(v) for s, v in values.items() if v > 0}
    out: dict = {
        "confidence": confidence,
        "lookback": lookback,
        "observations": 0,
        "var_pct": None,
        "cvar_pct": None,
        "var_krw": None,
        "cvar_krw": None,
        "hhi": None,
        "effective_n": None,
        "invested_pct": None,
        "weights": {},
        "risk_contribution": {},
        "missing": [],
        "note": None,
    }
    if equity <= 0:
        out["note"] = "총자산이 0 이하라 계산하지 않음"
        return out
    weights = {s: v / equity for s, v in held.items()}
    out["weights"] = {s: round(w, 6) for s, w in weights.items()}
    out["invested_pct"] = round(sum(weights.values()) * 100, 4)
    if not held:
        out.update(var_pct=0.0, cvar_pct=0.0, var_krw=0.0, cvar_krw=0.0, note="보유 종목 없음")
        return out
    total = sum(held.values())
    hhi = sum((v / total) ** 2 for v in held.values())
    out.update(hhi=round(hhi, 6), effective_n=round(1 / hhi, 4))
    rets = closes.pct_change(fill_method=None).tail(lookback)
    usable = [s for s in held if s in rets.columns and rets[s].notna().sum() >= MIN_OBS]
    out["missing"] = [s for s in held if s not in usable]
    rets = rets[usable].dropna() if usable else rets.iloc[:0]
    out["observations"] = len(rets)
    if len(rets) < MIN_OBS:
        out["note"] = f"함께 쓸 수 있는 수익률 {len(rets)}일 < {MIN_OBS}일 — VaR 를 계산하지 않음"
        return out
    w = np.array([weights[s] for s in usable])
    var, cvar = var_cvar(rets.to_numpy() @ w, confidence)
    out.update(
        var_pct=round(var * 100, 4),
        cvar_pct=round(cvar * 100, 4),
        var_krw=round(var * equity),
        cvar_krw=round(cvar * equity),
    )
    rc = risk_contributions(w, np.atleast_2d(np.cov(rets.to_numpy(), rowvar=False)))
    out["risk_contribution"] = {s: round(float(x), 6) for s, x in zip(usable, rc, strict=True)}
    if out["missing"]:
        out["note"] = "시세 부족 종목은 위험 0 으로 빠져 있어 VaR 가 실제보다 작다"
    return out


__all__ = ["portfolio_risk", "risk_contributions", "var_cvar"]
