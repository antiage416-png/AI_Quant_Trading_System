"""워크포워드 (PRD F-V3) — 확장 창 학습 → 다음 test_months 개월 예측, purge h + embargo 거래일.

fold k 의 검증 블록 [T_k, E_k] (검증 구간을 test_months 개월씩 자른 것)
학습 행 = 개발 시작 ≤ date ≤ D[pos(T_k) − purge − embargo − 1]  그리고  label_end < T_k
          (D = 데이터에 있는 날짜 목록. 학습 마지막 날과 검증 첫날 사이에 purge + embargo 거래일을 비운다.
           label_end 조건은 종목 결측으로 h행 뒤가 더 멀어진 경우까지 막는 이중 장치.)
표본 외 예측(검증 블록의 행)만 이어 붙인다. 학습 행으로 예측한 값은 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .model import RidgeModel


@dataclass
class Fold:
    index: int
    train_start: str | None
    train_end: str | None
    label_end_max: str | None
    test_start: str
    test_end: str
    gap_days: int  # 학습 마지막 날 다음 ~ 검증 첫날 전 사이의 거래일 수
    n_train: int
    n_test: int
    skipped: str | None = None
    early_stop: dict | None = None  # LightGBM: 정지 판단에 쓴 구간(학습 창 안)·나무 수

    def to_dict(self) -> dict:
        return asdict(self)


def split_blocks(dates: pd.DatetimeIndex, start, end, months: int) -> list[pd.DatetimeIndex]:
    """[start, end] 안의 데이터 날짜를 months 개월 블록으로. 빈 블록은 뺀다."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    blocks = []
    lo = start
    while lo <= end:
        hi = min(lo + pd.DateOffset(months=months) - pd.Timedelta(days=1), end)
        sel = dates[(dates >= lo) & (dates <= hi)]
        if len(sel):
            blocks.append(sel)
        lo = hi + pd.Timedelta(days=1)
    return blocks


def train_mask(
    data: pd.DataFrame, dates: pd.DatetimeIndex, dev_start, test_start, purge: int, embargo: int
) -> pd.Series:
    pos = int(dates.searchsorted(test_start))
    last = pos - purge - embargo - 1
    if last < 0:
        return pd.Series(False, index=data.index)
    cutoff = dates[last]
    return (
        (data["date"] >= pd.Timestamp(dev_start))
        & (data["date"] <= cutoff)
        & data["label_end"].notna()
        & (data["label_end"] < test_start)
    )


def run_walkforward(
    data: pd.DataFrame,
    *,
    features: list[str],
    periods: dict,
    horizon: int,
    purge: int,
    embargo: int,
    test_months: int,
    alpha: float,
    mode: str,
    clip: float = 3.0,
    min_train_rows: int = 500,
    model_factory=None,
) -> tuple[pd.DataFrame, list[Fold]]:
    """data = prepare() 결과(긴 표). → (표본 외 예측 표[date, symbol, pred, label, fold], fold 목록).

    model_factory() 는 fold 마다 새 모델을 만든다(기본 Ridge). 모델은 그 fold 의 학습 행만 받는다.
    """
    if purge < horizon:
        raise ValueError(f"purge({purge}) 는 라벨 기간 h({horizon}) 이상이어야 합니다.")
    dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    val = periods["validation"]
    folds: list[Fold] = []
    preds = []
    for k, block in enumerate(split_blocks(dates, val["start"], val["end"], test_months)):
        t0, t1 = block[0], block[-1]
        mask = train_mask(data, dates, periods["development"]["start"], t0, purge, embargo)
        train = RidgeModel.trainable(data.loc[mask], features)
        test = data.loc[(data["date"] >= t0) & (data["date"] <= t1)]
        info = dict(
            index=k,
            train_start=None,
            train_end=None,
            label_end_max=None,
            test_start=t0.date().isoformat(),
            test_end=t1.date().isoformat(),
            gap_days=0,
            n_train=len(train),
            n_test=len(test),
        )
        if len(train):
            te = train["date"].max()
            info.update(
                train_start=train["date"].min().date().isoformat(),
                train_end=te.date().isoformat(),
                label_end_max=train["label_end"].max().date().isoformat(),
                gap_days=int(dates.searchsorted(t0) - dates.searchsorted(te) - 1),
            )
        if len(train) < min_train_rows:
            folds.append(Fold(**info, skipped=f"학습 행 {len(train)} < {min_train_rows}"))
            continue
        model = model_factory() if model_factory else RidgeModel(features, alpha, mode, clip)
        model.fit(train)
        info["early_stop"] = getattr(model, "early_stop", None) or None
        out = test[["date", "symbol", "label", "label_end"]].copy()
        out["pred"] = model.predict(test)
        out["fold"] = k
        if getattr(model, "is_classifier", False):
            out["pred_class"] = model.predict_class(test)
            out["true_class"] = pd.Series(model.classes(test["target"]), index=test.index).where(test["target"].notna())
        preds.append(out)
        folds.append(Fold(**info))
    if not preds:
        raise ValueError("표본 외 예측이 없습니다 — 개발 구간 자료가 부족합니다.")
    return pd.concat(preds, ignore_index=True), folds
