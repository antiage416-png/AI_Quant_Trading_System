# 출처: lumina-invest local-py/lumina_local/config.py @ 3459717
# 변경: BASE_DIR 를 레포 루트로, 상태 저장 경로를 SQLite(db_path)로, broker 선택(--broker) 추가,
#       config/ 디렉터리 경로(costs.json·krx_holidays.json) 추가.
"""설정 — 환경변수(.env) 또는 CLI 인자로 덮어쓴다.

우선순위: CLI 인자 > 환경변수 > .env > 아래 기본값. .env 는 선택이며,
없으면 기본값으로 동작한다(내부 가상장부 + Yahoo 시세).
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # 레포 루트
CONFIG_DIR = BASE_DIR / "config"


def _load_dotenv(path: Path) -> None:
    """의존성 없이 .env 를 환경변수로 올린다(이미 있는 값은 덮어쓰지 않는다)."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1 : value.find(value[0], 1)]  # 따옴표 안은 그대로
        else:  # 줄 끝 주석(공백 + #)을 뗀다 — .env.example 을 그대로 복사해 쓸 수 있게
            value = re.split(r"(?:^|\s)#", value, maxsplit=1)[0].strip()
        os.environ.setdefault(key.strip(), value)


def _str(key: str, default: str) -> str:
    return (os.getenv(key) or default).strip()


def _int(key: str, default: int) -> int:
    try:
        return int(_str(key, str(default)))
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(_str(key, str(default)))
    except ValueError:
        return default


def _bool(key: str, default: bool) -> bool:
    return _str(key, "true" if default else "false").lower() in ("1", "true", "yes", "on")


def _list(key: str, default: list[str]) -> list[str]:
    raw = _str(key, "")
    return [s.strip() for s in raw.split(",") if s.strip()] or list(default)


def _path(key: str, default: Path) -> Path:
    """상대경로는 레포 루트 기준으로 해석한다."""
    raw = _str(key, "")
    if not raw:
        return default
    p = Path(raw)
    return p if p.is_absolute() else BASE_DIR / p


@dataclass
class Settings:
    # ── 실행 ────────────────────────────────────────────────────────────
    data_dir: Path = BASE_DIR / "data"
    cycle_sec: int = 180  # 루프 주기(초)
    mode: str = "paper"  # paper = 내부 가상장부만 / live = 브로커 주문까지
    broker: str = "auto"  # auto = live 이고 키가 있으면 KIS, 아니면 mock / mock = 항상 mock / kis
    market_data_source: str = "yahoo"  # yahoo | kis | mock(오프라인 테스트)
    user_id: str = "local"  # 저장소 안에서 계정을 구분하는 키

    # ── 종목 선정 ───────────────────────────────────────────────────────
    symbol_source: str = "ai"  # ai = 점수 상위 N / manual = selected_symbols
    selected_symbols: list[str] = field(default_factory=list)
    ai_top_n: int = 3
    strategy_id: str = ""  # strategies/<id>/v<n>.json (approved) 을 쓰면 스펙 규칙으로 판정
    signal_mode: str = "spec"  # spec = approved 스펙 규칙(기본) / custom = 점수 임계값 + MA20 추세 필터 (PRD F-C1)
    spec_universe_strict: bool = True  # 스펙 universe 밖 종목은 규칙 미적용·매수 안 함 (PRD F-S3)
    custom_buy_score: int = 1
    custom_sell_score: int = -1
    custom_trend_filter: bool = True
    candle_period: str = "2y"
    candle_cache_hours: float = 6.0

    # ── 주문 크기 ───────────────────────────────────────────────────────
    initial_capital: float = 10_000_000.0
    per_trade_budget: float = 1_000_000.0
    buy_ratio: float = 1.0
    sell_ratio: float = 0.5

    # ── 위험관리 ────────────────────────────────────────────────────────
    risk_daily_loss_limit_pct: float = 3.0
    risk_max_position_pct: float = 30.0
    risk_max_orders_per_day: int = 20
    risk_cooldown_min: int = 30
    risk_per_trade_pct: float = 1.0  # ATR 룰: 한 번에 잃어도 되는 자산 %(PRD F-R1, 0 = 끔). 스펙 값이 있으면 스펙 우선
    risk_atr_mult: float = 2.0  # ATR 룰: 손절 폭 = ATR × 이 값
    risk_var_confidence: float = 0.95  # VaR/CVaR 신뢰수준(F-R4)
    risk_var_lookback: int = 250  # VaR 과거 거래일 수
    risk_sector_cap_pct: float = 50.0  # 섹터 비중 상한(PRD F-R2), 0 = 끔

    # ── 공격 모드(분봉 단기, PRD D9: 1차 제외) ─────────────────────────
    aggressive: bool = False
    aggressive_candle_interval: str = "5m"
    aggressive_candle_range: str = "5d"
    aggressive_cache_min: int = 2
    aggressive_cooldown_min: int = 3
    aggressive_max_orders_per_day: int = 300
    aggressive_max_buys_per_cycle: int = 2
    aggressive_max_sells_per_cycle: int = 3
    aggressive_force_buy: bool = False  # PRD F-C1: 공격 모드는 1차 제외, force_buy 기본 OFF
    aggressive_take_profit_pct: float = 1.5
    aggressive_stop_loss_pct: float = 1.0

    # ── KIS(live 모드에서만 사용) ───────────────────────────────────────
    kis_app_key: str = ""
    kis_app_secret: str = ""
    kis_account_no: str = ""  # 8자리 CANO + 2자리 상품코드
    kis_paper: bool = True  # True = 모의투자 서버(openapivts)
    kis_real_enabled: bool = False  # 실전 전환 2중 확인의 설정 쪽(PRD F-O9). M4 에서는 켜도 real_guard 가 막는다
    kis_enforce_market_hours: bool = True
    http_timeout: float = 15.0

    # ── 알림(선택) ─────────────────────────────────────────────────────
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        _load_dotenv(env_file or (BASE_DIR / ".env"))
        return cls(
            data_dir=_path("LOCAL_DATA_DIR", BASE_DIR / "data"),
            cycle_sec=_int("QUANT_CYCLE_SEC", 180),
            mode=_str("QUANT_MODE", "paper").lower(),
            broker=_str("QUANT_BROKER", "auto").lower(),
            market_data_source=_str("MARKET_DATA_SOURCE", "yahoo").lower(),
            user_id=_str("LOCAL_USER_ID", "local"),
            symbol_source=_str("QUANT_SYMBOL_SOURCE", "ai").lower(),
            selected_symbols=_list("QUANT_SELECTED_SYMBOLS", []),
            ai_top_n=_int("QUANT_AI_TOP_N", 3),
            strategy_id=_str("QUANT_STRATEGY_ID", ""),
            signal_mode=_str("QUANT_SIGNAL_MODE", "spec").lower(),
            spec_universe_strict=_bool("QUANT_SPEC_UNIVERSE_STRICT", True),
            custom_buy_score=_int("QUANT_CUSTOM_BUY_SCORE", 1),
            custom_sell_score=_int("QUANT_CUSTOM_SELL_SCORE", -1),
            custom_trend_filter=_bool("QUANT_CUSTOM_TREND_FILTER", True),
            candle_period=_str("QUANT_CANDLE_PERIOD", "2y"),
            candle_cache_hours=_float("QUANT_CANDLE_CACHE_HOURS", 6.0),
            initial_capital=_float("QUANT_INITIAL_CAPITAL", 10_000_000.0),
            per_trade_budget=_float("QUANT_PER_TRADE_BUDGET", 1_000_000.0),
            buy_ratio=_float("QUANT_BUY_RATIO", 1.0),
            sell_ratio=_float("QUANT_SELL_RATIO", 0.5),
            risk_daily_loss_limit_pct=_float("RISK_DAILY_LOSS_LIMIT_PCT", 3.0),
            risk_max_position_pct=_float("RISK_MAX_POSITION_PCT", 30.0),
            risk_max_orders_per_day=_int("RISK_MAX_ORDERS_PER_DAY", 20),
            risk_cooldown_min=_int("RISK_COOLDOWN_MIN", 30),
            risk_sector_cap_pct=_float("RISK_SECTOR_CAP_PCT", 50.0),
            risk_per_trade_pct=_float("RISK_PER_TRADE_PCT", 1.0),
            risk_atr_mult=_float("RISK_ATR_MULT", 2.0),
            risk_var_confidence=_float("RISK_VAR_CONFIDENCE", 0.95),
            risk_var_lookback=_int("RISK_VAR_LOOKBACK", 250),
            aggressive=_bool("QUANT_AGGRESSIVE_MODE", False),
            aggressive_candle_interval=_str("QUANT_AGGRESSIVE_CANDLE_INTERVAL", "5m"),
            aggressive_candle_range=_str("QUANT_AGGRESSIVE_CANDLE_RANGE", "5d"),
            aggressive_cache_min=_int("QUANT_AGGRESSIVE_CACHE_MIN", 2),
            aggressive_cooldown_min=_int("QUANT_AGGRESSIVE_COOLDOWN_MIN", 3),
            aggressive_max_orders_per_day=_int("QUANT_AGGRESSIVE_MAX_ORDERS_PER_DAY", 300),
            aggressive_max_buys_per_cycle=_int("QUANT_AGGRESSIVE_MAX_BUYS_PER_CYCLE", 2),
            aggressive_max_sells_per_cycle=_int("QUANT_AGGRESSIVE_MAX_SELLS_PER_CYCLE", 3),
            aggressive_force_buy=_bool("QUANT_AGGRESSIVE_FORCE_BUY", False),
            aggressive_take_profit_pct=_float("QUANT_AGGRESSIVE_TAKE_PROFIT_PCT", 1.5),
            aggressive_stop_loss_pct=_float("QUANT_AGGRESSIVE_STOP_LOSS_PCT", 1.0),
            kis_app_key=_str("KIS_APP_KEY", ""),
            kis_app_secret=_str("KIS_APP_SECRET", ""),
            kis_account_no=_str("KIS_ACCOUNT_NO", ""),
            kis_paper=_bool("KIS_PAPER", True),
            kis_real_enabled=_bool("KIS_REAL_ENABLED", False),
            kis_enforce_market_hours=_bool("KIS_ENFORCE_MARKET_HOURS", True),
            http_timeout=_float("HTTP_TIMEOUT", 15.0),
            telegram_bot_token=_str("TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=_str("TELEGRAM_CHAT_ID", ""),
        )

    # ── 파생 값 ─────────────────────────────────────────────────────────
    @property
    def db_path(self) -> Path:
        """SQLite 저장소(주문·사이클 로그·위험 상태·스냅샷)."""
        return self.data_dir / "qts.db"

    @property
    def state_path(self) -> Path:
        """구 local-py state.json 위치(마이그레이션 원본 기본값)."""
        return self.data_dir / "state.json"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def costs_path(self) -> Path:
        return CONFIG_DIR / "costs.json"

    @property
    def holidays_path(self) -> Path:
        return CONFIG_DIR / "krx_holidays.json"

    @property
    def orders_config_path(self) -> Path:
        return CONFIG_DIR / "orders.json"

    @property
    def run_mode(self) -> str:
        """PRD F-C1 운영 모드 이름: paper(내부 가상 체결) / mock(live + 모의 브로커) / kis_paper / kis_live."""
        if self.mode != "live":
            return "paper"
        if self.broker == "mock" or not self.kis_configured():
            return "mock"
        return "kis_paper" if self.kis_paper else "kis_live"

    def kis_configured(self) -> bool:
        return bool(self.kis_app_key and self.kis_app_secret and self.kis_account_no)

    def clamped(self) -> Settings:
        """원본 사이클이 적용하던 상·하한을 그대로 적용한 복사본."""
        return replace(
            self,
            mode=self.mode if self.mode in ("paper", "live") else "paper",
            broker=self.broker if self.broker in ("auto", "mock", "kis") else "auto",
            symbol_source=self.symbol_source if self.symbol_source in ("ai", "manual") else "ai",
            signal_mode=self.signal_mode if self.signal_mode in ("spec", "custom") else "spec",
            per_trade_budget=max(10_000.0, min(self.per_trade_budget, 10_000_000.0)),
            buy_ratio=max(0.1, min(self.buy_ratio, 1.0)),
            sell_ratio=max(0.1, min(self.sell_ratio, 1.0)),
            ai_top_n=max(1, self.ai_top_n),
            cycle_sec=max(10, self.cycle_sec),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        for secret in ("kis_app_key", "kis_app_secret", "kis_account_no", "telegram_bot_token", "telegram_chat_id"):
            d[secret] = "***" if d[secret] else ""
        return d
