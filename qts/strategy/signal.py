"""스펙 → 상태 신호 (PRD F-S5, §4.3).

상태 신호 = "이 종목을 지금 보유해야 하는가"(0/1). t일 종가로 확정되고 체결은 t+1 거래일 시가(엔진·사이클 공통).
  - entry 조건이 참이면 보유 시작(1), exit 조건이 참이면 해제(0), 둘 다 아니면 직전 상태 유지.
  - **exit 우선**: 같은 날 entry 와 exit 가 모두 참이면 0. (lumina formula.compute 는 매수 우선이었다)
  - 손절: 보유 중 종가 ≤ 진입가 × (1 − stop_loss_pct/100) 이면 해제. 진입가는 실제 체결가가 필요하므로
    백테스트에서는 엔진이(체결가 기준), 운영 사이클에서는 장부 평균단가로 `decide()` 가 판정한다.
    손절 뒤에는 상태 신호가 한 번 0 으로 돌아올 때까지 재진입하지 않는다(엔진 blocked 규칙과 동일).
  - universe strict(F-S3, 기본 ON): 스펙 universe 밖 종목은 규칙을 적용하지 않는다 → 상태 0.

ML 점수(§4.3 ①안: 규칙 = 후보 필터, ML = 순위·수량 가중)는 M3. 지금은 `combine(..., use="off")` 만 동작한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.panel import PricePanel
from ..features.formula import Evaluator, frame_from_panel
from .spec import StrategySpec


def state_series(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """entry·exit bool 시리즈 → 상태 0/1 (exit 우선)."""
    regime = pd.Series(np.nan, index=entry.index)
    regime[entry.to_numpy(dtype=bool)] = 1.0
    regime[exit_.to_numpy(dtype=bool)] = 0.0  # 나중에 덮어써서 exit 우선
    return regime.ffill().fillna(0.0).astype("int64")


@dataclass
class SymbolSignals:
    entry: pd.Series
    exit: pd.Series
    state: pd.Series
    score: pd.Series


def symbol_signals(df: pd.DataFrame, spec: StrategySpec) -> SymbolSignals:
    """한 종목 OHLCV(시간순, 결측 행 없음) → entry/exit/상태/점수."""
    ev = Evaluator(df, spec.params)
    entry = ev.condition(spec.entry)
    exit_ = ev.condition(spec.exit)
    score = ev.series(spec.indicator) if spec.indicator else pd.Series(np.nan, index=df.index)
    return SymbolSignals(entry, exit_, state_series(entry, exit_), score)


def in_universe(spec: StrategySpec, symbols: list[str], strict: bool = True) -> list[str]:
    """스펙 universe 를 적용한 종목. strict=False 면 교집합이 비었을 때 원래 목록(구 서버 동작)."""
    allowed = set(spec.universe)
    picked = [s for s in symbols if s in allowed]
    if not picked and not strict:
        return list(symbols)
    return picked


def build_spec_signals(
    panel: PricePanel, spec: StrategySpec, *, strict: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """패널 → (상태 표 int, 점수 표). legacy build_signals 와 같은 모양(엔진 입력).

    종목별로 종가가 있는 행만 써서 계산(추정 채움 없음)한 뒤 원래 날짜에 맞춘다. 상장 전 등 빈 날은 상태 0·점수 NaN.
    strict 이면 universe 밖 종목은 상태 0(규칙 미적용).
    """
    targets = set(in_universe(spec, panel.symbols, strict))
    states, scores = {}, {}
    for symbol in panel.symbols:
        if symbol not in targets:
            continue
        df = frame_from_panel(panel, symbol)
        sig = symbol_signals(df, spec)
        states[symbol] = sig.state
        scores[symbol] = sig.score
    idx = panel.close.index
    state_df = pd.DataFrame(states, index=idx).reindex(columns=panel.symbols).fillna(0).astype("int64")
    score_df = pd.DataFrame(scores, index=idx).reindex(columns=panel.symbols).astype("float64")
    return state_df, score_df


@dataclass(frozen=True)
class Decision:
    action: str  # buy | sell | hold | none
    reason: str


def decide(
    *,
    held: bool,
    state: int,
    close: float | None,
    entry_price: float | None,
    stop_loss_pct: float | None,
    stop_blocked: bool = False,
) -> Decision:
    """한 종목의 오늘 판단(운영 사이클용). 엔진의 일별 주문 계획과 같은 규칙.

    보유 중: 손절 → 신호 해제(state 0) → 유지. 미보유: state 1 이고 손절 차단이 아니면 매수 후보.
    """
    if held:
        if (
            stop_loss_pct is not None
            and close is not None
            and entry_price
            and close <= entry_price * (1 - stop_loss_pct / 100)
        ):
            return Decision("sell", f"손절: 종가 {close:,.0f} ≤ 진입가 {entry_price:,.0f} × (1 − {stop_loss_pct:g}%)")
        if state == 0:
            return Decision("sell", "청산 신호(상태 0)")
        return Decision("hold", "보유 유지(상태 1)")
    if state == 1:
        if stop_blocked:
            return Decision("none", "손절 후 재진입 대기(상태가 0 으로 돌아와야 함)")
        return Decision("buy", "진입 상태(상태 1)")
    return Decision("none", "미보유·상태 0")


def combine(candidates: list[str], ml_scores: dict[str, float] | None, use: str) -> list[str]:
    """규칙 후보 + ML 점수 → 최종 후보 순서(§4.3). off 만 구현(M3 에서 rank/weight)."""
    if use == "off" or ml_scores is None:
        return list(candidates)
    raise NotImplementedError(f"ml.use={use} 는 M3 에서 구현합니다.")
