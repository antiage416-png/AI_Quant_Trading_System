"""KRX 호가 단위 (PRD F-O4, 결함 #5) — 가격대 경계값·반올림 방향·n틱 이동."""

from __future__ import annotations

import random

import pytest

from qts.broker import tick


@pytest.mark.parametrize(
    ("price", "size"),
    [
        (1, 1),
        (1_999, 1),
        (2_000, 5),
        (4_995, 5),
        (4_999, 5),
        (5_000, 10),
        (19_990, 10),
        (20_000, 50),
        (49_950, 50),
        (50_000, 100),
        (199_900, 100),
        (200_000, 500),
        (499_500, 500),
        (500_000, 1_000),
        (2_500_000, 1_000),
    ],
)
def test_tick_size_boundaries(price, size):
    assert tick.tick_size(price) == size


def test_tick_size_rejects_non_positive():
    with pytest.raises(ValueError):
        tick.tick_size(0)


@pytest.mark.parametrize(
    ("price", "down", "up"),
    [
        (2_003, 2_000, 2_005),
        (1_999.4, 1_999, 2_000),  # 내림은 아래 구간(1원), 올림은 경계 2,000(5원 호가에도 맞음)
        (4_997, 4_995, 5_000),
        (5_003, 5_000, 5_010),
        (49_999, 49_950, 50_000),
        (50_049, 50_000, 50_100),
        (199_901, 199_900, 200_000),
        (200_100, 200_000, 200_500),
        (499_999, 499_500, 500_000),
        (500_001, 500_000, 501_000),
        (71_000, 71_000, 71_000),  # 이미 맞는 값은 그대로
    ],
)
def test_buy_rounds_down_sell_rounds_up(price, down, up):
    assert tick.align(price, "buy") == down == tick.round_down(price)
    assert tick.align(price, "sell") == up == tick.round_up(price)
    assert tick.is_on_tick(down) and tick.is_on_tick(up)
    assert down <= price <= up


@pytest.mark.parametrize(
    ("start", "n", "expected"),
    [
        (2_000, -1, 1_999),
        (1_999, 1, 2_000),
        (2_000, 1, 2_005),
        (49_950, 1, 50_000),
        (50_000, -1, 49_950),
        (50_000, 2, 50_200),
        (499_500, 1, 500_000),
        (500_000, -1, 499_500),
        (5_000, -2, 4_990),
    ],
)
def test_step_crosses_band_boundaries(start, n, expected):
    assert tick.step(start, n) == expected


def test_step_rejects_off_tick_and_below_one():
    with pytest.raises(ValueError):
        tick.step(2_001, 1)
    with pytest.raises(ValueError):
        tick.step(1, -1)


def test_limit_price_offsets_toward_fill():
    # 매수: 내림 후 +n틱, 매도: 올림 후 −n틱
    assert tick.limit_price(71_050, "buy", 0) == 71_000
    assert tick.limit_price(71_050, "buy", 1) == 71_100
    assert tick.limit_price(71_050, "sell", 0) == 71_100
    assert tick.limit_price(71_050, "sell", 1) == 71_000
    assert tick.limit_price(50_000, "buy", 1) == 50_100
    assert tick.limit_price(50_000, "sell", 1) == 49_950
    with pytest.raises(ValueError):
        tick.limit_price(50_000, "buy", -1)


def test_random_prices_always_land_on_tick():
    rng = random.Random(7)
    for _ in range(3_000):
        p = rng.uniform(1.5, 1_200_000)
        for side in ("buy", "sell"):
            for n in (0, 1, 3):
                lp = tick.limit_price(p, side, n)
                assert tick.is_on_tick(lp), (p, side, n, lp)
        assert tick.round_down(p) <= p <= tick.round_up(p)
