"""모델 종류 → 클래스. 파이프라인·레지스트리는 여기 함수만 쓴다(Ridge·LightGBM 을 같은 방식으로 다룸).

모든 모델의 공통 모양: fit(rows) / predict(rows) / contributions(rows) / to_dict() / from_dict(), 속성 features·mode·clip.
"""

from __future__ import annotations

from ..model import RidgeModel
from .lgbm import LgbmModel, LgbmUnavailable

MODEL_TYPES = ("ridge", "lgbm")


def make_model(cfg):
    """MlConfig → 학습 전 모델."""
    if cfg.model_type == "ridge":
        return RidgeModel(cfg.features, cfg.ridge_alpha, cfg.mode, cfg.zscore_clip)
    if cfg.model_type == "lgbm":
        return LgbmModel(cfg.features, cfg.lgbm, cfg.mode, cfg.zscore_clip)
    raise ValueError(f"model_type 은 {MODEL_TYPES} 중 하나: {cfg.model_type}")


def model_from_dict(data: dict):
    kind = data.get("type")
    if kind == "ridge":
        return RidgeModel.from_dict(data)
    if kind == "lgbm":
        return LgbmModel.from_dict(data)
    raise ValueError(f"지원하지 않는 모델 종류: {kind}")


__all__ = ["MODEL_TYPES", "LgbmModel", "LgbmUnavailable", "RidgeModel", "make_model", "model_from_dict"]
