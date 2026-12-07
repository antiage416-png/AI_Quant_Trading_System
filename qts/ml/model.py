# 출처: lumina-invest app/services/ml_symbol_score.py @ 3459717 (Ridge(alpha) + StandardScaler 아이디어)
# 변경: sklearn 없이 numpy 닫힌 해(정규방정식)로 구현, 종목 풀링(날짜별 단면 표준화)을 기본으로,
#       종목별 모델은 학습 구간 평균·표준편차로만 표준화(예측 구간 통계를 쓰지 않음). 원본처럼 전체 데이터로 학습하고
#       마지막 봉을 예측(표본 내)하지 않는다 — 학습 행은 호출자(워크포워드)가 고른다.
"""Ridge 회귀 (PRD F-M1). 예측값 = 5거래일 뒤 수익률(풀링 모드는 그날 단면 평균 대비 초과 수익률)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import cross_section_zscore

MODES = ("pooled", "per_symbol")


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """절편은 벌점 없이: 중심화한 뒤 (X'X + αI)β = X'y."""
    if len(y) == 0:
        raise ValueError("학습 행이 없습니다.")
    xm, ym = x.mean(axis=0), y.mean()
    xc, yc = x - xm, y - ym
    k = x.shape[1]
    beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(k), xc.T @ yc)
    return beta, float(ym - xm @ beta)


def prepare(
    dataset: pd.DataFrame, features: list[str], mode: str, clip: float = 3.0, min_count: int = 5
) -> pd.DataFrame:
    """학습·예측 입력 준비. pooled: 피처 날짜별 단면 z-score(±clip), 목표 = label − 그날 label 평균.
    per_symbol: 피처는 그대로(모델이 학습 구간 통계로 표준화), 목표 = label.
    """
    if mode not in MODES:
        raise ValueError(f"mode 는 {MODES} 중 하나: {mode}")
    if mode == "pooled":
        out = cross_section_zscore(dataset, features, clip=clip, min_count=min_count)
        day_mean = out.groupby("date")["label"].transform("mean")
        out["target"] = out["label"] - day_mean
    else:
        out = dataset.copy()
        out["target"] = out["label"]
    return out


class RidgeModel:
    """pooled: 계수 1벌. per_symbol: 종목별 계수 + 학습 구간 평균·표준편차."""

    def __init__(self, features: list[str], alpha: float = 1.0, mode: str = "pooled", clip: float = 3.0):
        if mode not in MODES:
            raise ValueError(f"mode 는 {MODES} 중 하나: {mode}")
        self.features = list(features)
        self.alpha = float(alpha)
        self.mode = mode
        self.clip = float(clip)
        self.params: dict = {}

    @staticmethod
    def trainable(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
        """피처·목표가 모두 있는 행만(라벨 없는 마지막 h행은 여기서 빠진다)."""
        return rows.dropna(subset=[*features, "target"])

    def fit(self, rows: pd.DataFrame) -> RidgeModel:
        rows = self.trainable(rows, self.features)
        if rows.empty:
            raise ValueError("학습할 행이 없습니다.")
        if self.mode == "pooled":
            beta, b0 = ridge_fit(rows[self.features].to_numpy(), rows["target"].to_numpy(), self.alpha)
            self.params = {"coef": beta.tolist(), "intercept": b0}
            return self
        per = {}
        for symbol, g in rows.groupby("symbol", sort=True):
            if len(g) < len(self.features) * 5:
                continue  # 행이 너무 적은 종목은 모델을 만들지 않는다(예측 NaN)
            x = g[self.features].to_numpy()
            mu, sd = x.mean(axis=0), x.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            xs = np.clip((x - mu) / sd, -self.clip, self.clip)
            beta, b0 = ridge_fit(xs, g["target"].to_numpy(), self.alpha)
            per[symbol] = {"coef": beta.tolist(), "intercept": b0, "mean": mu.tolist(), "std": sd.tolist()}
        if not per:
            raise ValueError("학습 가능한 종목이 없습니다.")
        self.params = {"symbols": per}
        return self

    def predict(self, rows: pd.DataFrame) -> pd.Series:
        """행별 예측. 피처에 NaN 이 있거나 (per_symbol) 모델 없는 종목은 NaN."""
        if not self.params:
            raise ValueError("학습되지 않은 모델입니다.")
        x = rows[self.features].to_numpy(dtype="float64")
        out = np.full(len(rows), np.nan)
        ok = ~np.isnan(x).any(axis=1)
        if self.mode == "pooled":
            beta = np.asarray(self.params["coef"])
            out[ok] = x[ok] @ beta + self.params["intercept"]
            return pd.Series(out, index=rows.index)
        syms = rows["symbol"].to_numpy()
        for symbol, p in self.params["symbols"].items():
            m = ok & (syms == symbol)
            if not m.any():
                continue
            xs = np.clip((x[m] - np.asarray(p["mean"])) / np.asarray(p["std"]), -self.clip, self.clip)
            out[m] = xs @ np.asarray(p["coef"]) + p["intercept"]
        return pd.Series(out, index=rows.index)

    def contributions(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """(행 × 피처 선형 기여 = 계수 × 표준화 피처값, 기저값 = 절편). 합 + 기저값 = predict(). LgbmModel 과 같은 형식."""
        if not self.params:
            raise ValueError("학습되지 않은 모델입니다.")
        x = rows[self.features].to_numpy(dtype="float64")
        out = np.full(x.shape, np.nan)
        base = np.full(len(rows), np.nan)
        ok = ~np.isnan(x).any(axis=1)
        if self.mode == "pooled":
            out[ok] = x[ok] * np.asarray(self.params["coef"])
            base[ok] = self.params["intercept"]
        else:
            syms = rows["symbol"].to_numpy()
            for symbol, p in self.params["symbols"].items():
                m = ok & (syms == symbol)
                xs = np.clip((x[m] - np.asarray(p["mean"])) / np.asarray(p["std"]), -self.clip, self.clip)
                out[m] = xs * np.asarray(p["coef"])
                base[m] = p["intercept"]
        return pd.DataFrame(out, index=rows.index, columns=self.features), pd.Series(base, index=rows.index)

    def to_dict(self) -> dict:
        return {
            "type": "ridge",
            "mode": self.mode,
            "alpha": self.alpha,
            "clip": self.clip,
            "features": self.features,
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, data: dict) -> RidgeModel:
        if data.get("type") != "ridge":
            raise ValueError(f"지원하지 않는 모델 종류: {data.get('type')}")
        m = cls(data["features"], data["alpha"], data["mode"], data.get("clip", 3.0))
        m.params = data["params"]
        return m


def to_scores(pred: pd.DataFrame, column: str = "pred") -> pd.Series:
    """예측 → 날짜별 단면 백분위 점수 0~1(가장 높은 예측 = 1). 그날 예측 1개면 0.5, NaN 은 NaN.

    PRD §4.3 weight = 수량 × (0.5 + 0.5·score) 의 score. 날짜 안에서만 비교하므로 누수가 없다.
    """
    r = pred.groupby("date")[column].rank(method="average")
    n = pred.groupby("date")[column].transform("count")
    score = (r - 1) / (n - 1).where(n > 1)
    return score.mask((n == 1) & pred[column].notna(), 0.5)
