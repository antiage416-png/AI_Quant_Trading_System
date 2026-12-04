"""OHLCV 패널 — 날짜 × 종목 표 5개(open·high·low·close·volume)로 다종목 일봉을 담는다.

- 인덱스: 정규화한 DatetimeIndex(시각 없음, KST 날짜). 종목 순서는 열 순서.
- 거래정지 표시(PRD F-D3): `halted` 를 따로 주지 않으면 거래량 0 인 날을 거래정지로 본다.
- `data_hash()` 는 백테스트 결과 재현성 기록용(F-B7).
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .universe import code_of

KST = timezone(timedelta(hours=9))
FIELDS = ("open", "high", "low", "close", "volume")


@dataclass
class PricePanel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    halted: pd.DataFrame | None = None  # True = 거래정지 확인(시가 체결 불가)

    def __post_init__(self) -> None:
        idx, cols = self.close.index, list(self.close.columns)
        for name in FIELDS:
            df = getattr(self, name)
            if not df.index.equals(idx) or list(df.columns) != cols:
                raise ValueError(f"{name} 표의 날짜·종목이 close 와 다릅니다.")
        if not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ValueError("패널 날짜는 중복 없이 시간순이어야 합니다.")
        if self.halted is None:
            self.halted = self.volume.eq(0) & self.close.notna()
        elif not self.halted.index.equals(idx) or list(self.halted.columns) != cols:
            raise ValueError("halted 표의 날짜·종목이 close 와 다릅니다.")

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> list[date]:
        return [ts.date() for ts in self.close.index]

    def select(self, symbols: Iterable[str]) -> PricePanel:
        cols = list(symbols)
        return PricePanel(*(getattr(self, f)[cols] for f in FIELDS), halted=self.halted[cols])

    def data_hash(self) -> str:
        """패널 내용의 sha256(앞 16자). 같은 데이터면 같은 값."""
        h = hashlib.sha256()
        for name in (*FIELDS, "halted"):
            df = getattr(self, name)
            h.update(name.encode())
            h.update(df.to_csv(float_format="%.6f", date_format="%Y-%m-%d").encode("utf-8"))
        return h.hexdigest()[:16]

    def to_candles(self, symbol: str) -> list[dict]:
        """구 local-py 형식 캔들 목록(legacy 백테스트 대조용). 종가가 없는 날은 뺀다."""
        out = []
        for ts in self.close.index:
            c = self.close.at[ts, symbol]
            if pd.isna(c):
                continue
            out.append(
                {
                    "time": int(datetime(ts.year, ts.month, ts.day, 9, tzinfo=KST).timestamp()),
                    "open": float(self.open.at[ts, symbol]),
                    "high": float(self.high.at[ts, symbol]),
                    "low": float(self.low.at[ts, symbol]),
                    "close": float(c),
                    "volume": float(self.volume.at[ts, symbol]),
                }
            )
        return out


def _index(days: Iterable) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(d) for d in days]).normalize()


def panel_from_candles(candles_by_symbol: dict[str, list[dict]]) -> PricePanel:
    """{symbol: [{"time"(epoch 초), open, high, low, close, volume}]} → 패널. 시각은 KST 날짜로 바꾼다."""
    fields: dict[str, dict[str, pd.Series]] = {f: {} for f in FIELDS}
    for symbol, candles in candles_by_symbol.items():
        rows = {}
        for c in candles:
            if c.get("close") is None:
                continue
            d = datetime.fromtimestamp(int(c["time"]), KST).date()
            if pd.Timestamp(d) in rows:
                # 어느 행이 맞는지 모르므로 고르지 않고 멈춘다(시각 변환 오류로 다른 날 봉을 덮어쓰는 것 방지)
                raise ValueError(f"{symbol} {d}: 같은 날짜의 시세가 2건 이상입니다.")
            rows[pd.Timestamp(d)] = c
        idx = pd.DatetimeIndex(sorted(rows))
        for f in FIELDS:
            fields[f][symbol] = pd.Series(
                [float(rows[t][f]) if rows[t].get(f) is not None else float("nan") for t in idx], index=idx
            )
    frames = {f: pd.DataFrame(fields[f]).sort_index() for f in FIELDS}
    return PricePanel(**frames)


def mock_panel(symbols: Iterable[str], days: Iterable, start_price: tuple[float, float] = (20_000, 200_000)) -> PricePanel:
    """네트워크 없는 결정적 일봉. 종목코드로 시드를 고정한 랜덤워크(local-py mock_candles 와 같은 과정)를
    주어진 거래일에 얹는다. 실행 시각과 무관하므로 날짜 기반 검증·재현성 테스트에 쓸 수 있다.
    """
    idx = _index(days)
    data: dict[str, dict[str, list]] = {f: {} for f in FIELDS}
    for symbol in symbols:
        rng = random.Random(int(hashlib.sha1(code_of(symbol).encode()).hexdigest()[:8], 16))
        price = rng.uniform(*start_price)
        o, h, lo, c, v = [], [], [], [], []
        for _ in idx:
            drift = rng.gauss(0, 0.012)
            close = max(1_000.0, price * (1 + drift))
            high = max(price, close) * (1 + abs(rng.gauss(0, 0.004)))
            low = min(price, close) * (1 - abs(rng.gauss(0, 0.004)))
            o.append(float(round(price)))
            h.append(float(round(high)))
            lo.append(float(round(low)))
            c.append(float(round(close)))
            v.append(float(rng.randint(10_000, 5_000_000)))
            price = close
        for f, values in zip(FIELDS, (o, h, lo, c, v), strict=True):
            data[f][symbol] = values
    frames = {f: pd.DataFrame(data[f], index=idx) for f in FIELDS}
    return PricePanel(**frames)


def panel_from_rows(rows: dict[str, dict[str, tuple]], volume: float = 1_000_000.0) -> PricePanel:
    """손계산 테스트용: {symbol: {"YYYY-MM-DD": (open, close)}} → 패널(high=max, low=min). 없는 칸은 NaN.

    값에 None 을 넣으면 그 필드가 결측이 된다. (open, close, volume) 세 값을 주면 거래량도 지정한다.
    """
    days = sorted({d for per in rows.values() for d in per})
    idx = _index(days)
    frames = {f: pd.DataFrame(index=idx, columns=list(rows), dtype="float64") for f in FIELDS}
    for symbol, per in rows.items():
        for d, values in per.items():
            ts = pd.Timestamp(d)
            o, c = values[0], values[1]
            vol = values[2] if len(values) > 2 else volume
            nums = [x for x in (o, c) if x is not None]
            frames["open"].at[ts, symbol] = o if o is not None else float("nan")
            frames["close"].at[ts, symbol] = c if c is not None else float("nan")
            frames["high"].at[ts, symbol] = max(nums) if nums else float("nan")
            frames["low"].at[ts, symbol] = min(nums) if nums else float("nan")
            frames["volume"].at[ts, symbol] = vol
    return PricePanel(**frames)
