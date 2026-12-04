# 출처: lumina-invest app/services/brokers/stock_coin_trade_gateway.py tick_size·align_price_to_tick @ 3459717
# 변경: 반올림 방향을 PRD F-O4 대로 바꿈(원본은 매수 올림·매도 내림 → qts 는 매수 내림·매도 올림:
#       호가 맞춤 때문에 의도보다 비싸게 사거나 싸게 팔지 않는다). 경계를 넘는 n틱 이동, 정수 원 단위 검사 추가.
"""KRX 호가 단위 (PRD F-O4, 결함 #5).

2023-01-25 개편 이후 코스피·코스닥 공통 표:
    가격         호가 단위
    ~ 2,000 미만       1
    2,000 ~ 5,000      5
    5,000 ~ 20,000    10
    20,000 ~ 50,000   50
    50,000 ~ 200,000 100
    200,000 ~ 500,000 500
    500,000 이상    1,000
가격대 경계값(2,000·5,000 …)은 위 구간에 속한다(2,000원의 호가 단위는 5원).
"""

from __future__ import annotations

import math

# (상한 미만, 호가 단위)
TICK_TABLE: tuple[tuple[int, int], ...] = (
    (2_000, 1),
    (5_000, 5),
    (20_000, 10),
    (50_000, 50),
    (200_000, 100),
    (500_000, 500),
)
TOP_TICK = 1_000


def tick_size(price: float) -> int:
    """가격 p 가 속한 구간의 호가 단위."""
    if price <= 0:
        raise ValueError(f"가격은 0보다 커야 합니다: {price}")
    for upper, tick in TICK_TABLE:
        if price < upper:
            return tick
    return TOP_TICK


def is_on_tick(price: float) -> bool:
    if price <= 0 or price != int(price):
        return False
    return int(price) % tick_size(price) == 0


def round_down(price: float) -> int:
    """호가 단위로 내림(매수). 결과가 아래 구간으로 떨어져도 그 구간의 호가 단위에 맞는다."""
    base = math.floor(price)
    if base <= 0:
        raise ValueError(f"가격은 1원 이상이어야 합니다: {price}")
    tick = tick_size(base)
    return (base // tick) * tick


def round_up(price: float) -> int:
    """호가 단위로 올림(매도). 올린 값이 위 구간 경계에 닿으면 그 경계값(위 구간 호가에도 맞음)."""
    base = math.ceil(price)
    if base <= 0:
        raise ValueError(f"가격은 1원 이상이어야 합니다: {price}")
    tick = tick_size(base)
    return base if base % tick == 0 else (base // tick + 1) * tick


def align(price: float, side: str) -> int:
    """매수 = 내림, 매도 = 올림 (PRD F-O4)."""
    if side == "buy":
        return round_down(price)
    if side == "sell":
        return round_up(price)
    raise ValueError(f"알 수 없는 주문 방향: {side}")


def step(price: int, n: int) -> int:
    """호가에 맞는 가격에서 n틱 이동(n<0 이면 아래로). 구간 경계를 넘으면 넘어간 구간의 호가 단위를 쓴다."""
    if not is_on_tick(price):
        raise ValueError(f"호가 단위에 맞지 않는 가격: {price}")
    p = int(price)
    for _ in range(abs(int(n))):
        if n > 0:
            p += tick_size(p)
        else:
            if p <= 1:
                raise ValueError("1원 아래로 내릴 수 없습니다")
            p -= tick_size(p - 1)
    return p


def limit_price(ref_price: float, side: str, offset_ticks: int = 0) -> int:
    """지정가 = 직전 현재가를 호가에 맞춘 뒤(매수 내림·매도 올림) 체결 쪽으로 n틱(매수 +n, 매도 −n).

    offset_ticks=0 이면 현재가 그대로(호가 맞춤만). 음수는 받지 않는다(체결 반대쪽으로 미는 설정은 실수로 본다).
    """
    if offset_ticks < 0:
        raise ValueError("offset_ticks 는 0 이상")
    base = align(ref_price, side)
    return step(base, offset_ticks if side == "buy" else -offset_ticks)


__all__ = ["TICK_TABLE", "align", "is_on_tick", "limit_price", "round_down", "round_up", "step", "tick_size"]
