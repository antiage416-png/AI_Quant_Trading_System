"""ML 평가 (PRD F-V4) — 날짜별 스피어만 IC, IC 양수 비율, t값, 분위 수익 차이. 정확도 단독 금지.

t값 주의: 라벨이 5거래일 수익률이라 이웃한 날의 IC 가 겹쳐(자기상관) 단순 t = 평균 / (표준편차/√n) 은 부풀려진다.
그래서 겹치지 않는 표본(h일 간격)으로 낸 t(`t_stat_nonoverlap`)도 함께 보고한다.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def daily_ic(pred: pd.DataFrame, min_count: int = 5, column: str = "pred", target: str = "label") -> pd.Series:
    """날짜별 스피어만 상관(예측 vs 실현 h일 수익률). 두 값이 모두 있는 종목 min_count 개 미만인 날은 뺀다."""
    rows = pred.dropna(subset=[column, target])
    out = {}
    for d, g in rows.groupby("date", sort=True):
        if len(g) < min_count:
            continue
        a, b = g[column].rank(), g[target].rank()
        if a.std() == 0 or b.std() == 0:
            continue
        out[d] = float(np.corrcoef(a, b)[0, 1])
    return pd.Series(out, dtype="float64")


def _t(values: pd.Series) -> float | None:
    n = len(values)
    if n < 2:
        return None
    sd = float(values.std(ddof=1))
    return None if sd == 0 else float(values.mean()) / (sd / math.sqrt(n))


def ic_summary(ic: pd.Series, horizon: int = 5) -> dict:
    if ic.empty:
        return {
            "days": 0,
            "ic_mean": None,
            "ic_std": None,
            "ic_positive_ratio": None,
            "t_stat": None,
            "t_stat_nonoverlap": None,
            "nonoverlap_days": 0,
        }
    every = ic.iloc[::horizon]
    return {
        "days": int(len(ic)),
        "ic_mean": round(float(ic.mean()), 6),
        "ic_std": round(float(ic.std(ddof=1)), 6) if len(ic) > 1 else None,
        "ic_positive_ratio": round(float((ic > 0).mean()), 6),
        "t_stat": _r(_t(ic)),
        "t_stat_nonoverlap": _r(_t(every)),
        "nonoverlap_days": int(len(every)),
    }


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def quantile_spread(pred: pd.DataFrame, quantiles: int = 5, min_count: int = 5, column: str = "pred") -> dict:
    """날짜별로 예측 상위 1/q 종목 평균 수익 − 하위 1/q 평균(h일 수익률). 평균·양수 비율."""
    rows = pred.dropna(subset=[column, "label"])
    spreads, tops, bottoms = [], [], []
    for _d, g in rows.groupby("date", sort=True):
        if len(g) < max(min_count, quantiles):
            continue
        k = max(1, len(g) // quantiles)
        g = g.sort_values(column, kind="stable")
        bottom, top = float(g["label"].iloc[:k].mean()), float(g["label"].iloc[-k:].mean())
        spreads.append(top - bottom)
        tops.append(top)
        bottoms.append(bottom)
    if not spreads:
        return {"days": 0, "spread_mean": None, "top_mean": None, "bottom_mean": None, "spread_positive_ratio": None}
    s = pd.Series(spreads)
    return {
        "days": len(spreads),
        "quantiles": quantiles,
        "spread_mean": round(float(s.mean()), 6),
        "top_mean": round(float(np.mean(tops)), 6),
        "bottom_mean": round(float(np.mean(bottoms)), 6),
        "spread_positive_ratio": round(float((s > 0).mean()), 6),
    }


def class_report(pred: pd.DataFrame) -> dict:
    """3-class 일 때만: 클래스별 정밀도·재현율 + '항상 상승' 기준선(= 상승 비율) 대비 상승 정밀도 개선(F-V4)."""
    rows = pred.dropna(subset=["pred_class", "true_class"])
    out: dict = {"rows": len(rows), "classes": {}}
    for k, name in ((0, "down"), (1, "flat"), (2, "up")):
        said, real = rows["pred_class"] == k, rows["true_class"] == k
        hit = int((said & real).sum())
        out["classes"][name] = {
            "precision": round(hit / int(said.sum()), 6) if said.any() else None,
            "recall": round(hit / int(real.sum()), 6) if real.any() else None,
            "predicted": int(said.sum()),
            "actual": int(real.sum()),
        }
    base = out["classes"]["up"]["actual"] / len(rows) if len(rows) else None
    up = out["classes"]["up"]["precision"]
    out["always_up_precision"] = None if base is None else round(base, 6)
    out["up_precision_gain"] = None if up is None or base is None else round(up - base, 6)
    return out


def evaluate(pred: pd.DataFrame, horizon: int = 5, quantiles: int = 5, min_count: int = 5) -> dict:
    ic = daily_ic(pred, min_count)
    by_fold = {}
    if "fold" in pred.columns:
        for k, g in pred.groupby("fold", sort=True):
            s = ic_summary(daily_ic(g, min_count), horizon)
            by_fold[int(k)] = {"days": s["days"], "ic_mean": s["ic_mean"], "ic_positive_ratio": s["ic_positive_ratio"]}
    extra = {"classes": class_report(pred)} if "pred_class" in pred.columns else {}
    return {
        **extra,
        "ic": ic_summary(ic, horizon),
        "quantile": quantile_spread(pred, quantiles, min_count),
        "by_fold": by_fold,
        "rows": int(pred["pred"].notna().sum()),
    }
