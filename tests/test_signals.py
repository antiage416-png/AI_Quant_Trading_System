"""증분 신호 계산이 원본 경로(봉마다 quant_indicators 재계산, O(n²))와 같은 판정을 내는지 대조."""

from __future__ import annotations

import pytest

from qts import strategy
from qts.calendar import KrxCalendar
from qts.data.panel import mock_panel
from qts.features.indicators import quant_indicators
from qts.strategy.signals import BUY_ACTIONS, MIN_BARS, SELL_ACTIONS, build_signals, symbol_signals

DAYS = KrxCalendar({}, [2024, 2025]).trading_days("2024-01-01", "2025-03-31")


def original_states(closes: list[float], spec: dict | None) -> tuple[list[int], list[float | None]]:
    """local-py 백테스트가 하던 방식: 앞 i+1개 캔들로 매번 처음부터 계산."""
    held, states, scores = 0, [], []
    for i in range(len(closes)):
        window = [{"time": k, "close": c} for k, c in enumerate(closes[: i + 1])]
        ind = quant_indicators("X", window)
        sig = ind.get("signal") or {}
        if not sig:
            states.append(held)
            scores.append(None)
            continue
        if spec:
            sig = strategy.apply_to_signal(sig, spec, None, ind)
        if sig["action"] in BUY_ACTIONS:
            held = 1
        elif sig["action"] in SELL_ACTIONS:
            held = 0
        states.append(held)
        scores.append(float(sig.get("score", 0)))
    return states, scores


@pytest.mark.parametrize("spec_id", [None, *strategy.available()])
@pytest.mark.parametrize("symbol", ["005930.KS", "058470.KQ"])
def test_incremental_equals_original(spec_id, symbol):
    spec = strategy.load(spec_id) if spec_id else None
    closes = mock_panel([symbol], DAYS[:260]).close[symbol].tolist()
    assert symbol_signals(closes, spec) == original_states(closes, spec)


def test_states_are_binary_and_start_flat():
    panel = mock_panel(["005930.KS", "000660.KS"], DAYS)
    state, score = build_signals(panel.close, strategy.load("ma-cross-basic"))
    assert set(state.to_numpy().ravel()) <= {0, 1}
    assert (state.iloc[: MIN_BARS - 1] == 0).all().all()
    assert score.iloc[: MIN_BARS - 1].isna().all().all()
    assert state.to_numpy().sum() > 0  # 실제로 보유 구간이 생긴다
