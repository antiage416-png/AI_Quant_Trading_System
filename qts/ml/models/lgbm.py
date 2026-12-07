# 출처(아이디어): lumina-invest app/services/xai.py @ 3459717 (pred_contrib=True, 다중분류 블록 자르기)
# 변경: 학습은 새로 작성. 원본은 예측 클래스 블록 하나만 설명했지만, 여기서는 3-class 도 '상승 − 하락' 로그 확률비 하나를
#       예측값으로 써서 (상승 블록 − 하락 블록) 기여의 합이 예측값과 정확히 같다.
"""LightGBM (PRD F-M2) — 회귀(기본) 또는 3-class. 피처·라벨·워크포워드는 Ridge 와 같다(pooled 만).

early stopping: 검증(표본 외) 구간은 절대 보지 않는다. 받은 **학습 창 안에서** 마지막 early_stopping_fraction 날짜를 떼어
정지 시점(나무 수)을 정하고, 그 앞 행 중 라벨이 그 구간과 겹치는 행은 뺀다(purge). 그 나무 수로 학습 창 전체를 다시 학습한다.

예측값(pred)
  regression  5거래일 뒤 초과 수익률
  multiclass  log(P(상승) / P(하락)) — 하락 = target < −class_threshold, 상승 = target > +class_threshold
두 경우 모두 contributions() 의 피처 기여 합 + 기저값 = pred (TreeSHAP 가법성).
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OBJECTIVES = ("regression", "multiclass")
DOWN, FLAT, UP = 0, 1, 2
DEFAULTS = {
    "objective": "regression",
    "class_threshold": 0.02,
    "num_leaves": 15,
    "learning_rate": 0.03,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "max_rounds": 500,
    "early_stopping_rounds": 50,
    "early_stopping_fraction": 0.2,
    "seed": 42,
}
# 우리 설정 이름(LightGBM 에 넘기지 않는 것)
_OWN = ("objective", "class_threshold", "max_rounds", "early_stopping_rounds", "early_stopping_fraction", "seed")


class LgbmUnavailable(ValueError):
    pass


def _lightgbm():
    """필요할 때만 import(Ridge 만 쓰면 lightgbm 없이도 돈다). 시스템에 libgomp 가 없으면 가상환경 lib/ 것을 먼저 올린다."""
    local = Path(sys.prefix) / "lib" / "libgomp.so.1"
    if local.exists():
        try:
            ctypes.CDLL(str(local), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
    try:
        import lightgbm
    except (ImportError, OSError) as exc:
        raise LgbmUnavailable(
            f"lightgbm 을 쓸 수 없습니다({exc}). `pip install lightgbm`, libgomp 오류면 `sudo apt install libgomp1`."
        ) from exc
    return lightgbm


class LgbmModel:
    def __init__(self, features: list[str], params: dict | None = None, mode: str = "pooled", clip: float = 3.0):
        if mode != "pooled":
            raise ValueError("LightGBM 은 pooled 모드만 지원합니다.")
        unknown = set(params or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"알 수 없는 lgbm 설정: {sorted(unknown)}")
        self.features = list(features)
        self.config = {**DEFAULTS, **(params or {})}
        if self.config["objective"] not in OBJECTIVES:
            raise ValueError(f"lgbm.objective 는 {OBJECTIVES} 중 하나")
        if not 0 < self.config["early_stopping_fraction"] < 1:
            raise ValueError("early_stopping_fraction 은 0~1 사이")
        self.mode = mode
        self.clip = float(clip)
        self.early_stop: dict = {}
        self._booster = None

    @property
    def is_classifier(self) -> bool:
        return self.config["objective"] == "multiclass"

    # ── 학습 ────────────────────────────────────────────────────────────
    def classes(self, target: pd.Series) -> np.ndarray:
        th = self.config["class_threshold"]
        return np.where(target > th, UP, np.where(target < -th, DOWN, FLAT))

    def inner_split(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """학습 창 → (정지 판단용 학습, 정지 판단용 검증). 검증 = 창의 마지막 날짜들, 학습 = 라벨이 그 전에 끝나는 행."""
        dates = np.sort(rows["date"].unique())
        n_valid = max(1, int(round(len(dates) * self.config["early_stopping_fraction"])))
        if n_valid >= len(dates):
            raise ValueError("early stopping 구간을 나눌 날짜가 부족합니다.")
        start = pd.Timestamp(dates[-n_valid])
        fit = rows.loc[(rows["date"] < start) & (rows["label_end"] < start)]
        return fit, rows.loc[rows["date"] >= start]

    def fit(self, rows: pd.DataFrame) -> LgbmModel:
        lgb = _lightgbm()
        rows = rows.dropna(subset=[*self.features, "target", "label_end"]).sort_values(
            ["date", "symbol"], kind="stable"
        )
        if rows.empty:
            raise ValueError("학습할 행이 없습니다.")
        inner, valid = self.inner_split(rows)
        if inner.empty:
            raise ValueError("early stopping 용 학습 행이 없습니다.")
        c = self.config
        params = {k: v for k, v in c.items() if k not in _OWN}
        params.update(
            objective=c["objective"],
            seed=c["seed"],
            deterministic=True,
            force_row_wise=True,
            num_threads=1,
            verbosity=-1,
        )
        if self.is_classifier:
            params["num_class"] = 3

        def dataset(df: pd.DataFrame):
            y = self.classes(df["target"]) if self.is_classifier else df["target"].to_numpy()
            return lgb.Dataset(df[self.features].to_numpy(), y, feature_name=self.features, free_raw_data=True)

        d_inner = dataset(inner)
        probe = lgb.train(
            params,
            d_inner,
            num_boost_round=c["max_rounds"],
            valid_sets=[lgb.Dataset(
                valid[self.features].to_numpy(),
                self.classes(valid["target"]) if self.is_classifier else valid["target"].to_numpy(),
                reference=d_inner,
            )],
            callbacks=[lgb.early_stopping(c["early_stopping_rounds"], verbose=False)],
        )  # fmt: skip
        rounds = max(1, int(probe.best_iteration or c["max_rounds"]))
        self._booster = lgb.train(params, dataset(rows), num_boost_round=rounds)
        self.early_stop = {
            "rounds": rounds,
            "fit_until": inner["date"].max().date().isoformat(),
            "valid_start": valid["date"].min().date().isoformat(),
            "valid_end": valid["date"].max().date().isoformat(),
            "valid_label_end": valid["label_end"].max().date().isoformat(),
        }
        return self

    # ── 예측·설명 ───────────────────────────────────────────────────────
    def _need(self):
        if self._booster is None:
            raise ValueError("학습되지 않은 모델입니다.")
        return self._booster

    def _ok(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = rows[self.features].to_numpy(dtype="float64")
        return x, ~np.isnan(x).any(axis=1)

    def predict(self, rows: pd.DataFrame) -> pd.Series:
        """피처에 NaN 이 있으면 NaN(Ridge 와 같음)."""
        booster = self._need()
        x, ok = self._ok(rows)
        out = np.full(len(rows), np.nan)
        if ok.any():
            raw = np.asarray(booster.predict(x[ok], raw_score=True))
            out[ok] = raw[:, UP] - raw[:, DOWN] if self.is_classifier else raw
        return pd.Series(out, index=rows.index)

    def predict_class(self, rows: pd.DataFrame) -> pd.Series:
        booster = self._need()
        x, ok = self._ok(rows)
        out = np.full(len(rows), np.nan)
        if ok.any():
            out[ok] = np.asarray(booster.predict(x[ok])).argmax(axis=1)
        return pd.Series(out, index=rows.index)

    def contributions(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """(행 × 피처 TreeSHAP 기여, 기저값). 기여 합 + 기저값 = predict()."""
        booster = self._need()
        x, ok = self._ok(rows)
        n = len(self.features)
        out = np.full((len(rows), n + 1), np.nan)
        if ok.any():
            c = np.asarray(booster.predict(x[ok], pred_contrib=True))
            if self.is_classifier:  # (피처 + 기저) 블록이 클래스 순서로 이어져 있다
                c = c.reshape(len(c), 3, n + 1)
                c = c[:, UP, :] - c[:, DOWN, :]
            out[ok] = c
        return (
            pd.DataFrame(out[:, :n], index=rows.index, columns=self.features),
            pd.Series(out[:, n], index=rows.index),
        )

    # ── 저장 ────────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "type": "lgbm",
            "mode": self.mode,
            "clip": self.clip,
            "features": self.features,
            "config": self.config,
            "early_stop": self.early_stop,
            "booster": self._need().model_to_string(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> LgbmModel:
        if data.get("type") != "lgbm":
            raise ValueError(f"LightGBM 모델이 아닙니다: {data.get('type')}")
        m = cls(data["features"], data["config"], data["mode"], data.get("clip", 3.0))
        m.early_stop = data.get("early_stop") or {}
        m._booster = _lightgbm().Booster(model_str=data["booster"])
        return m
