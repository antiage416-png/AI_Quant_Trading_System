# 출처: lumina-invest app/services/patterns.py @ 3459717 (캔들 모양·지지저항·돌파·갭 판정 조건)
# 변경: 매수·매도를 부추기는 설명과 종합 점수(pattern_score·bias)는 뺐다. 갭 '메움'은 뒤에 온 봉으로 판정하므로 따로 표시한다.
#       원본은 나중에 메워졌는지로 갭 이름(돌파 갭·메워진 갭)을 바꿔, 같은 갭의 이름이 시간이 지나면 달라졌다.
"""일봉 차트 모양 찾기. 모양의 이름과 사실만 낸다 — 전망이나 매매 신호가 아니다."""

from __future__ import annotations

import pandas as pd

MIN_BARS = 65
NOTE = "차트 모양을 찾은 것이며 전망이나 매매 신호가 아닙니다."
HINDSIGHT = "사후 판정 — 갭이 난 뒤의 봉을 보고 안 것이며, 갭이 난 날에는 알 수 없었습니다."
PIVOT_NOTE = "사후 판정 — 고점·저점 앞뒤 5봉을 보고 정한 값입니다."
SHAPES = {
    "doji": ("도지", "시가와 종가가 거의 같은 봉"),
    "hammer": ("해머", "긴 아래꼬리와 작은 몸통"),
    "hanging_man": ("교수형", "오르던 중에 나온, 긴 아래꼬리와 작은 몸통"),
    "inverted_hammer": ("역해머", "긴 위꼬리와 작은 몸통"),
    "shooting_star": ("유성형", "오르던 중에 나온, 긴 위꼬리와 작은 몸통"),
    "bullish_engulfing": ("상승 장악형", "앞 음봉을 덮는 양봉"),
    "bearish_engulfing": ("하락 장악형", "앞 양봉을 덮는 음봉"),
    "morning_star": ("샛별형", "긴 음봉, 작은 봉, 긴 양봉이 이어짐"),
    "evening_star": ("석별형", "긴 양봉, 작은 봉, 긴 음봉이 이어짐"),
    "three_white_soldiers": ("적삼병", "몸통이 큰 양봉 3개가 이어져 오름"),
    "three_black_crows": ("흑삼병", "몸통이 큰 음봉 3개가 이어져 내림"),
    "bullish_marubozu": ("상승 마루보즈", "꼬리가 거의 없는 큰 양봉"),
    "bearish_marubozu": ("하락 마루보즈", "꼬리가 거의 없는 큰 음봉"),
}


def frame(candles: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(candles).dropna(subset=["open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Seoul").dt.strftime("%Y-%m-%d")
    return df.drop_duplicates("date", keep="last").sort_values("time").reset_index(drop=True)


def _bar(df: pd.DataFrame, i: int) -> dict:
    o, h, lo, c = (float(df.at[i, k]) for k in ("open", "high", "low", "close"))
    body, rng = abs(c - o), max(h - lo, 1e-9)
    return {"o": o, "c": c, "body": body, "pct": body / rng, "upper": h - max(o, c), "lower": min(o, c) - lo,
            "bull": c > o, "bear": c < o}  # fmt: skip


def candle_shapes(df: pd.DataFrame, i: int) -> list[str]:
    """i 번째 봉에서 완성된 모양. i 까지의 봉만 본다."""
    if i < 24:
        return []
    b, p1, p2 = _bar(df, i), _bar(df, i - 1), _bar(df, i - 2)
    avg = float((df["close"] - df["open"]).abs().iloc[i - 19 : i + 1].mean())
    rising = float(df.at[i - 1, "close"]) / float(df.at[i - 6, "close"]) - 1 > 0.03
    out = []
    if b["pct"] <= 0.1:
        out.append("doji")
    elif b["pct"] >= 0.9 and b["body"] >= avg:
        out.append("bullish_marubozu" if b["bull"] else "bearish_marubozu")
    if b["pct"] <= 0.35 and b["lower"] >= 2 * b["body"] and b["upper"] <= b["body"]:
        out.append("hanging_man" if rising else "hammer")
    if b["pct"] <= 0.35 and b["upper"] >= 2 * b["body"] and b["lower"] <= b["body"]:
        out.append("shooting_star" if rising else "inverted_hammer")
    covers = b["body"] > p1["body"]
    if b["bull"] and p1["bear"] and b["c"] >= p1["o"] and b["o"] <= p1["c"] and covers:
        out.append("bullish_engulfing")
    if b["bear"] and p1["bull"] and b["o"] >= p1["c"] and b["c"] <= p1["o"] and covers:
        out.append("bearish_engulfing")
    star, mid = p2["body"] > avg and p1["body"] < avg * 0.5 and b["body"] > avg, (p2["o"] + p2["c"]) / 2
    if star and p2["bear"] and b["bull"] and b["c"] > mid:
        out.append("morning_star")
    if star and p2["bull"] and b["bear"] and b["c"] < mid:
        out.append("evening_star")
    big = min(b["pct"], p1["pct"], p2["pct"]) > 0.5
    if big and b["bull"] and p1["bull"] and p2["bull"] and b["c"] > p1["c"] > p2["c"]:
        out.append("three_white_soldiers")
    if big and b["bear"] and p1["bear"] and p2["bear"] and b["c"] < p1["c"] < p2["c"]:
        out.append("three_black_crows")
    return out


def levels(df: pd.DataFrame, window: int = 5, lookback: int = 120, tolerance_pct: float = 1.0) -> dict:
    """가장 가까운 지지·저항: 고점·저점을 가격이 비슷한 것끼리 묶은 평균."""
    d = df.tail(lookback).reset_index(drop=True)
    last, points = float(d["close"].iloc[-1]), []
    for i in range(window, len(d) - window):
        around = d.iloc[i - window : i + window + 1]
        if d.at[i, "high"] == around["high"].max():
            points.append(float(d.at[i, "high"]))
        if d.at[i, "low"] == around["low"].min():
            points.append(float(d.at[i, "low"]))
    groups: list[list[float]] = []
    for p in sorted(points):
        if groups and (p / (sum(groups[-1]) / len(groups[-1])) - 1) * 100 <= tolerance_pct:
            groups[-1].append(p)
        else:
            groups.append([p])
    rows = [{"price": round(sum(g) / len(g)), "touches": len(g)} for g in groups]
    rows = [r | {"distance_pct": round((r["price"] / last - 1) * 100, 2)} for r in rows]
    below, above = [r for r in rows if r["price"] < last], [r for r in rows if r["price"] > last]
    return {
        "support": max(below, key=lambda r: r["price"], default=None),
        "resistance": min(above, key=lambda r: r["price"], default=None),
        "note": PIVOT_NOTE,
    }


def events(df: pd.DataFrame) -> list[str]:
    """마지막 봉의 사건. 마지막 봉까지만 본다."""
    close, vol = df["close"].astype(float), df["volume"].fillna(0).astype(float)
    last, out = float(close.iloc[-1]), []
    hi, lo = float(close.iloc[-21:-1].max()), float(close.iloc[-21:-1].min())
    if last > hi:
        out.append(f"종가 {last:,.0f}원이 앞 20일 최고 종가 {hi:,.0f}원보다 높음")
    if last < lo:
        out.append(f"종가 {last:,.0f}원이 앞 20일 최저 종가 {lo:,.0f}원보다 낮음")
    if len(close) >= 252:
        year = close.tail(252)
        if last >= float(year.max()):
            out.append("최근 1년 최고 종가")
        if last <= float(year.min()):
            out.append("최근 1년 최저 종가")
    diff = close.rolling(20).mean() - close.rolling(60).mean()
    for ago in range(5):
        now, before = diff.iloc[-1 - ago], diff.iloc[-2 - ago]
        if now > 0 >= before or now < 0 <= before:
            name = "골든크로스(20일선이 60일선 위로)" if now > 0 else "데드크로스(20일선이 60일선 아래로)"
            out.append(f"{name}: {df['date'].iloc[-1 - ago]}")
            break
    ratio = float(vol.iloc[-1] / max(vol.tail(20).mean(), 1e-9))
    if ratio >= 2:
        out.append(f"거래량이 20일 평균의 {ratio:.1f}배")
    return out


def gaps(df: pd.DataFrame, lookback: int = 5, min_pct: float = 1.0) -> list[dict]:
    out = []
    for i in range(len(df) - 1, max(len(df) - 1 - lookback, 0), -1):
        o, ph, pl, pc = (float(x) for x in (df.at[i, "open"], *(df.at[i - 1, k] for k in ("high", "low", "close"))))
        pct = (o / pc - 1) * 100
        if o > ph and pct >= min_pct:
            name, filled = "갭 상승", float(df["low"].iloc[i:].min()) <= ph
        elif o < pl and -pct >= min_pct:
            name, filled = "갭 하락", float(df["high"].iloc[i:].max()) >= pl
        else:
            continue
        out.append({"date": df.at[i, "date"], "name": name, "gap_pct": round(pct, 2), "filled": filled, "filled_note": HINDSIGHT})  # fmt: skip
    return out


def summarize(candles: list[dict], lookback: int = 5) -> dict | None:
    """봉이 모자라면 None."""
    df = frame(candles) if candles else pd.DataFrame()
    if len(df) < MIN_BARS:
        return None
    shapes = [
        {"date": df.at[i, "date"], "name": SHAPES[k][0], "shape": SHAPES[k][1]}
        for i in range(len(df) - 1, len(df) - 1 - lookback, -1)
        for k in candle_shapes(df, i)
    ]
    return {
        "price_date": df["date"].iloc[-1],
        "close": round(float(df["close"].iloc[-1]), 2),
        "candle_patterns": shapes,
        "events": events(df),
        "gaps": gaps(df, lookback),
        "levels": levels(df),
        "note": NOTE,
    }
