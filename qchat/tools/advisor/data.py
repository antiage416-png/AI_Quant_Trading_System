"""트레이딩 DB 조회와 직렬화. 계산(합계·비율)은 여기서 끝내 모델이 숫자를 만들지 않게 한다."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from qts.broker import orders as O
from qts.calendar import load_calendar
from qts.data.universe import STOCK_MAP
from qts.store import queries as Q

from ...engine.tools import ToolInputError

KST = ZoneInfo("Asia/Seoul")
MAX_N, MAX_DAYS = 20, 90
CLOSE = (15, 30)
ALIASES = {
    "네이버": "035420.KS",
    "하이닉스": "000660.KS",
    "삼전": "005930.KS",
    "삼성sds": "018260.KS",
    "엔씨": "036570.KS",
    "아모레": "090430.KS",
    "엘지생활건강": "051900.KS",
}


def now_kst() -> datetime:
    return datetime.now(KST)


class TradingData:
    """호출마다 읽기 전용(mode=ro)으로 연다. clock·paths 는 평가·테스트에서 바꾼다."""

    def __init__(
        self,
        db_path: Path,
        *,
        sector_cap_pct: float | None = None,
        clock: Callable[[], datetime] = now_kst,
        spec_root: Path | None = None,
        model_root: Path | None = None,
        candles: Callable[[str], dict] | None = None,
    ):
        self.db_path, self.sector_cap_pct, self.clock = Path(db_path), sector_cap_pct, clock
        self.spec_root, self.model_root = spec_root, model_root
        self._candles = candles

    def candles(self, symbol: str) -> dict:
        """일봉. qts 시세 캐시(없으면 Yahoo)를 쓴다 — 증권사(KIS) API 는 부르지 않는다."""
        if self._candles:
            return self._candles(symbol)
        from qts.config import Settings
        from qts.data.market_data import MarketData

        return MarketData(Settings.from_env(), kis_client=None).daily_candles(symbol)

    @contextmanager
    def open(self, user_id: str) -> Iterator[Q.ReadOnlyDB]:
        if not self.db_path.exists():
            raise ToolInputError("트레이딩 기록이 아직 없습니다(qts 사이클을 한 번도 실행하지 않음)")
        db = Q.open_readonly(self.db_path, user_id)
        try:
            yield db
        except sqlite3.OperationalError as e:
            raise RuntimeError(f"트레이딩 DB 를 읽지 못했습니다: {e}") from e
        finally:
            db.close()

    def today(self) -> date:
        return self.clock().astimezone(KST).date()

    def stale_warning(self, asof: str | None) -> str | None:
        """asof 뒤에 끝난 거래일이 하나라도 있으면 경고."""
        if not asof:
            return "기록 시각을 알 수 없는 데이터입니다."
        try:
            d = date.fromisoformat(kst_day(asof))
            now = self.clock().astimezone(KST)
            end = now.date() if (now.hour, now.minute) >= CLOSE else now.date() - timedelta(days=1)
            passed = [x for x in load_calendar().trading_days(d, end) if x > d] if end > d else []
        except ValueError:
            return None
        return f"마지막 기록({d}) 뒤로 {len(passed)}거래일이 지난 데이터입니다." if passed else None

    def since(self, value: str | None, default_days: int = 30) -> str:
        today = self.today()
        if value is None:
            return (today - timedelta(days=default_days)).isoformat()
        d = parse_date(value)
        if d < today - timedelta(days=MAX_DAYS):
            raise ToolInputError(f"since 는 최근 {MAX_DAYS}일 안이어야 합니다({today - timedelta(days=MAX_DAYS)} 이후)")
        return d.isoformat()


def kst_day(asof: str) -> str:
    """ISO 시각·날짜·사이클 time(UTC, 시간대 없음) → KST 날짜."""
    return asof if re.fullmatch(r"\d{4}-\d\d-\d\d", asof) else O.kst_date(asof)


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ToolInputError("날짜는 YYYY-MM-DD 형식이어야 합니다") from None


def resolve_symbol(value: str) -> str:
    """'삼성전자'·'005930'·'005930.KS' → 시스템 종목 코드. 모르는 종목은 비슷한 이름을 알려 준다."""
    v = value.strip()
    key = re.sub(r"\s+", "", v).lower()
    if ALIASES.get(key) in STOCK_MAP:
        return ALIASES[key]
    for s, info in STOCK_MAP.items():
        if key in (s.lower(), s.split(".")[0], re.sub(r"\s+", "", info["name"]).lower()):
            return s
    near = [i["name"] for i in STOCK_MAP.values() if key and (key in i["name"].lower() or i["name"].lower() in key)]
    hint = f" 비슷한 종목: {', '.join(near[:5])}" if near else ""
    raise ToolInputError(f"'{v}' 는 시스템이 다루는 종목이 아닙니다.{hint}")


def name_of(symbol: str | None) -> str:
    return STOCK_MAP.get(symbol or "", {}).get("name") or symbol or ""


def num(v, digits: int = 2):
    """반올림. NaN·무한대는 None, 소수점이 없으면 정수."""
    if v is None or isinstance(v, bool):
        return v
    f = float(v)
    if not math.isfinite(f):
        return None
    r = round(f, digits)
    return int(r) if r == int(r) else r


def neutral(text: str) -> str:
    """신호 이름 '강력 매수/매도'는 권유 문구로 읽히므로 뜻이 같은 '강한 매수/매도 신호'로 바꿔 보여 준다."""
    return re.sub(r"강력\s*(매수|매도)", r"강한 \1 신호", text)


def kst_iso(asof: str | None) -> str:
    """시간대가 없는 기록(사이클 time)은 UTC 다. 사용자에게는 한국 시각으로 보여 준다."""
    if not asof or re.fullmatch(r"\d{4}-\d\d-\d\d", asof):
        return asof or ""
    d = datetime.fromisoformat(asof)
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).astimezone(KST).isoformat(timespec="seconds")


def out(tool: str, data, summary: str, asof: str | None, **source) -> dict:
    return {"data": data, "summary": summary, "source": {"tool": tool, **source}, "asof": kst_iso(asof)}
