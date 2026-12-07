"""사전 점검 `qts preflight`. 하나라도 실패하면 실전 사이클은 주문하지 않는다(LiveGuard). 브로커를 호출하지 않는다."""

from __future__ import annotations

import shutil
import socket
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..backtest.costs import load_costs
from ..broker import orders as O
from ..calendar import KST, load_calendar
from ..ml import registry
from ..strategy.spec import latest_approved
from .limits import load_limits, load_live_config, sync_limits

NTP_EPOCH = 2_208_988_800  # 1900 → 1970 초


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def ntp_offset(servers: list[str], timeout: float = 2.0) -> float:
    """표준시 − 내 시계(초). 서버를 차례로 시도하고 모두 실패하면 OSError."""
    last: Exception | None = None
    for host in servers:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
                sk.settimeout(timeout)
                t0 = time.time()
                sk.sendto(b"\x1b" + 47 * b"\0", (host, 123))
                data, _ = sk.recvfrom(512)
                t1 = time.time()
            if len(data) < 48:
                raise OSError("NTP 응답이 짧음")
            sec, frac = struct.unpack("!II", data[40:48])
            if sec == 0:
                raise OSError("NTP 시각 없음")
            return sec - NTP_EPOCH + frac / 2**32 - (t0 + t1) / 2
        except OSError as exc:
            last = exc
    raise OSError(f"시각 서버에 연결하지 못함: {last}")


def environment_of(run_mode: str) -> str:
    """run_mode → orders.environment."""
    return {"kis_live": "real", "mock": "mock"}.get(run_mode, "paper")


def unresolved_orders(store, environment: str) -> list[O.Order]:
    """UNKNOWN 전부 + 사람이 확인 처리(orders-resolve)하지 않은 LOST."""
    rows = O.OrderBook(store, environment).list((O.UNKNOWN, O.LOST))
    return [o for o in rows if o.status == O.UNKNOWN or not o.extra.get("resolved")]


def run_preflight(
    settings,
    store,
    *,
    environment: str | None = None,
    signal_mode: str | None = None,
    now: datetime | None = None,
    config_path: Path | None = None,
    models_root: Path | None = None,
    spec_root: Path | None = None,
    clock_offset: Callable[[list[str]], float] = ntp_offset,
) -> list[Check]:
    env = environment or environment_of(settings.run_mode)
    year = (now or datetime.now(KST)).astimezone(KST).year
    mode = signal_mode or settings.signal_mode
    checks: list[Check] = []
    spec = None

    def check(name: str, fn: Callable[[], tuple[bool, str]]) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - 점검 자체의 오류도 실패로 본다
            ok, detail = False, f"점검 오류: {exc}"
        checks.append(Check(name, ok, detail))

    def holidays():
        cal = load_calendar(settings.holidays_path)
        if year not in cal.years:
            return False, f"{year}년 휴장일 없음 — config/krx_holidays.json"
        if year in cal.unverified_years:
            return False, f"{year}년 휴장일이 미확인(verified=false) — KRX 공지로 확인 필요"
        return True, f"{year}년 등록·확인됨"

    def costs():
        c = load_costs(settings.costs_path)
        rates = {m: c.sell_tax_rate(year, m) for m in ("KOSPI", "KOSDAQ")}
        return True, f"{year}년 매도세율 " + ", ".join(f"{m} {float(r):.2%}" for m, r in rates.items())

    def strategy():
        nonlocal spec
        if mode != "spec":
            return False, f"signal_mode={mode} — 실전은 approved 스펙(spec 모드)만 씁니다"
        if not settings.strategy_id:
            return False, "QUANT_STRATEGY_ID 가 없음"
        spec = latest_approved(settings.strategy_id, spec_root)
        return (True, spec.label()) if spec else (False, f"approved 스펙 없음: {settings.strategy_id}")

    def model():
        if spec is None:
            return False, "스펙이 없어 확인할 수 없음"
        if not spec.ml.enabled:
            return True, "스펙이 ML 을 쓰지 않음 — 모델 필요 없음"
        meta = (
            registry.load_model(spec.ml.model_id, models_root)[1]
            if spec.ml.model_id
            else registry.latest_adopted(models_root)
        )
        if not meta or meta.get("adopted") is not True:
            return False, "스펙이 ML 을 쓰는데 채택(adopted)된 모델이 없음"
        return True, meta["model_id"]

    def orders():
        rows = unresolved_orders(store, env)
        if rows:
            return False, f"{len(rows)}건: " + ", ".join(f"{o.client_order_id}({o.status})" for o in rows[:3])
        return True, "0건"

    def kill():
        store.refresh_risk()
        if store.risk.get("kill_switch") or store.risk.get("auto_enabled") is False:
            return False, f"정지 상태: {store.risk.get('halt_reason') or '사유 없음'}"
        return True, "해제"

    def disk():
        need = float(load_live_config(config_path)["preflight"]["min_free_mb"])
        free = shutil.disk_usage(settings.data_dir).free / 1e6
        return free >= need, f"여유 {free:,.0f}MB (기준 {need:,.0f}MB)"

    def db():
        conn = store.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "INSERT INTO events (user_id, time, kind, detail) VALUES (?, '', 'preflight_probe', '{}')",
                (store.user_id,),
            )
        finally:
            conn.rollback()
        return True, "쓰기 가능"

    def clock():
        cfg = load_live_config(config_path)["preflight"]
        limit = float(cfg["max_clock_skew_sec"])
        off = float(clock_offset(cfg["ntp_servers"]))
        return abs(off) <= limit, f"오차 {off:+.2f}초 (기준 ±{limit:g}초)"

    def limits():
        lim = load_limits(config_path)
        raised = sync_limits(store, lim)
        text = f"1회 {lim.max_order_krw:,}원 · 일 {lim.max_daily_krw:,}원 · 일 {lim.max_orders_per_day}건 · {lim.max_positions}종목"
        return True, text + (f" (상향 기록: {', '.join(raised)})" if raised else "")

    check("휴장일 파일", holidays)
    check("비용 파일", costs)
    check("approved 스펙", strategy)
    check("채택 모델", model)
    check("미해결 UNKNOWN·LOST", orders)
    check("비상정지 해제", kill)
    check("디스크", disk)
    check("DB 쓰기", db)
    check("시계 오차", clock)
    check("실전 한도 설정", limits)
    return checks


def table(checks: list[Check]) -> str:
    return "\n".join(f"{'통과' if c.ok else '실패':<3} {c.name}: {c.detail}" for c in checks)
