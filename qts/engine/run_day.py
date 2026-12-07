"""하루 운영 일정 `qts run-day` (PRD F-C2, 작업 11).

    (전일 종가 확정 확인) 신호 계산 → order_start(09:00, 늦은 개장일은 개장 시각) 이후 주문 → confirm_interval 마다
    체결 확인(열린 주문이 없거나 confirm_until 이면 멈춤) → report_at(15:40) 최종 확인·스냅샷·장부↔잔고 대조·일일 리포트

스케줄러는 두지 않는다(단일 프로세스). OS cron/launchd 예시는 docs/ops/schedule.md.
시계·대기 함수를 주입할 수 있어 테스트는 가짜 시계로 하루를 몇 밀리초에 돈다.
"""

from __future__ import annotations

import json
import logging
import time as _time
from collections.abc import Callable
from datetime import UTC, datetime, time
from pathlib import Path

from ..broker import orders as O
from ..calendar import KST, load_calendar, market_state
from ..report import daily
from .cycle import Cycle

logger = logging.getLogger(__name__)


class RunDay:
    def __init__(
        self,
        cycle: Cycle,
        *,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = _time.sleep,
        wait: bool = True,
        reports_dir: Path | None = None,
    ):
        if cycle.orders is None:
            raise ValueError("run-day 는 live 모드(--mode live, 브로커 mock 또는 KIS 모의)에서만 돈다")
        self.cycle = cycle
        self.orders = cycle.orders
        self.cfg = cycle.order_cfg or self.orders.cfg
        self.cal = cycle.calendar or load_calendar(cycle.settings.holidays_path)
        cycle.calendar = self.cal
        self.clock = clock or cycle.clock or (lambda: datetime.now(UTC))
        self.sleep = sleep
        self.wait = wait
        self.reports_dir = Path(reports_dir) if reports_dir else cycle.settings.data_dir / "reports"
        self.log: list[str] = []

    def now(self) -> datetime:
        return self.clock().astimezone(KST)

    def _say(self, msg: str) -> None:
        logger.info(msg)
        self.log.append(f"{self.now():%H:%M:%S} {msg}")

    def _wait_until(self, t: time) -> None:
        if not self.wait:
            return
        while self.now().time() < t:
            target = self.now().replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
            self.sleep(max(1.0, min(300.0, (target - self.now()).total_seconds())))

    def run(self) -> dict:
        store = self.cycle.store
        day = self.now().date()
        result: dict = {"date": day.isoformat(), "mode": self.cycle.settings.run_mode, "status": "ok", "confirms": []}
        state, why = market_state(self.now(), self.cal)
        if state in ("closed_day", "unknown_calendar"):
            self._say(f"주문하지 않음: {why}")
            result.update(status="skipped", reason=why)
            store.log_event("run_day", result)
            return result
        open_t, close_t, note = self.cal.session_hours(day)
        start_t = max(self.cfg.order_start, open_t)
        until_t = min(self.cfg.confirm_until, close_t)
        if note:
            self._say(f"장 시간 변경일: {note} ({open_t:%H:%M}~{close_t:%H:%M})")

        # 1~2. 주문 시각까지 기다렸다가 사이클(신호 = 직전 거래일 종가, 주문 직전 현재가 재조회)
        self._wait_until(start_t)
        if self.now().time() >= until_t and self.wait:
            self._say("주문 가능 시각이 지났습니다 — 주문 없이 확인·리포트만")
            cycle_log = None
        else:
            self._say("사이클 시작(신호 계산 → 위험 게이트 → 주문)")
            cycle_log = self.cycle.run_cycle()
            result["cycle_id"] = cycle_log["cycle_id"]
            result["orders"] = cycle_log.get("orders") or []
            result["cycle_errors"] = cycle_log.get("errors") or []
            if cycle_log.get("risk", {}).get("halt"):
                result["status"] = "halted"
            elif cycle_log.get("skip_reason"):
                result["status"], result["reason"] = "no_orders", cycle_log["skip_reason"]
            self._say(
                f"주문 {len(result['orders'])}건 / 생략 {len(cycle_log.get('risk', {}).get('skipped') or [])}건 / "
                f"오류 {len(result['cycle_errors'])}건 / 기준일 {cycle_log['data'].get('asof')}"
            )

        # 3. 체결 확인 반복(리밸런싱 코어를 켰으면 제안·승인 대기·매도 뒤 매수도 여기서 진행)
        reb = self._rebalancer()
        if reb is not None and result["status"] == "ok" and cycle_log is not None:
            result["rebalance"] = self._rebalance(reb.check)
        while True:
            waiting = reb is not None and (reb.active() or reb.pending())
            if not self.orders.book.list(O.OPEN) and not waiting:
                break
            if not self.wait or self.now().time() >= until_t:
                break
            self.sleep(self.cfg.confirm_interval_sec)
            summary = self.orders.confirm()
            result["confirms"].append({k: v for k, v in summary.items() if k != "slippage_pct"})
            self._say(
                f"체결 확인: 확인 {summary['checked']} / 갱신 {summary['updated']} / 체결 {summary['filled']} / "
                f"취소요청 {summary['cancel_requested']} / LOST {summary['lost']}"
            )
            if reb is not None:
                self._rebalance(reb.advance)

        # 4. 15:40 리포트·스냅샷
        self._wait_until(self.cfg.report_at)
        final = self.orders.confirm()
        result["confirms"].append({k: v for k, v in final.items() if k != "slippage_pct"})
        if reb is not None:
            self._rebalance(reb.advance)
        report = self.daily_report(day.isoformat(), cycle_log)
        result.update(report=str(report["path"]), reconcile=report["reconcile"], lost=report["lost"])
        if report["reconcile"] is None:
            result["status"] = "balance_unavailable"
        result["daily_report"] = self._final_report(day.isoformat())
        store.log_event("run_day", {k: v for k, v in result.items() if k != "confirms"})
        return result

    def _rebalancer(self):
        core = self.cycle.core
        if core is None or not core.active(self.orders.env):
            return None
        from ..rebalance.service import Rebalancer

        return Rebalancer(self.cycle, core)

    def _rebalance(self, step: Callable[[], dict | None]) -> dict | None:
        """코어 쪽 오류가 전략의 체결 확인·리포트를 멈추지 않게 한다."""
        try:
            out = step()
        except Exception as exc:  # noqa: BLE001
            self._say(f"리밸런싱 오류: {exc}")
            self.orders.notifier.alert("rebalance_error", f"리밸런싱 오류: {exc}")
            return {"error": str(exc)}
        if out:
            self._say(
                f"리밸런싱: #{out.get('run_id') or out.get('id') or '-'} {out.get('status') or out.get('reason')}"
            )
        return out

    def _final_report(self, day: str) -> str | None:
        """위험 지표(F-R4) → reports/YYYY-MM-DD.md → 일일 요약 알림. 실패해도 하루 운영 결과는 남긴다."""
        try:
            daily.update_snapshot_risk(self.cycle.store, self.cycle.market, day, self.cycle.settings, now=self.now())
        except Exception as exc:  # noqa: BLE001
            self._say(f"위험 지표 계산 실패: {exc}")
        try:
            path, report = daily.write_report(self.cycle.store, day, self.reports_dir)
            self.orders.notifier.notice("daily_summary", daily.summary_text(report))
        except Exception as exc:  # noqa: BLE001
            self._say(f"일일 리포트 실패: {exc}")
            return None
        return str(path)

    # ── 일일 리포트 ──────────────────────────────────────────────────────
    def daily_report(self, day: str, cycle_log: dict | None) -> dict:
        store, mgr = self.cycle.store, self.orders
        todays = [o for o in mgr.book.list() if o.day == day]
        reconcile, account, acct_err = None, None, None
        try:
            account = mgr.account()
            reconcile = mgr.reconcile(account)
            positions = {
                k: {kk: h[kk] for kk in ("quantity", "avg_price", "current_price") if kk in h}
                for k, h in account.holdings.items()
            }
            initial = store.initial
            summary = {
                "cash_balance": round(account.cash, 2),
                "holdings_value": round(account.holdings_value, 2),
                "total_equity": round(account.total_eval, 2),
                "initial_capital": initial,
                "pnl_pct": round((account.total_eval / initial - 1) * 100, 2) if initial > 0 else None,
            }
            store.record_snapshot(
                day, summary, {"reconcile": reconcile, "source": "run_day", "environment": mgr.env}, positions=positions
            )
        except Exception as exc:  # noqa: BLE001
            acct_err = str(exc)
        lost = [o for o in todays if o.status == O.LOST]
        alerts = [e for e in store.events(limit=500) if e["kind"] == "alert" and O.kst_date(e["time"]) == day]
        lines = [
            f"# 일일 리포트 {day} ({self.cycle.settings.run_mode})",
            "",
            f"- 사이클: {cycle_log['cycle_id'] if cycle_log else '없음'} · 기준일 {cycle_log['data'].get('asof') if cycle_log else '-'}",
            f"- 주문 {len(todays)}건 · 체결 {sum(o.status == O.FILLED for o in todays)} · 부분 {sum(o.status == O.PARTIALLY_FILLED for o in todays)}"
            f" · 취소 {sum(o.status == O.CANCELLED for o in todays)} · 거부 {sum(o.status == O.REJECTED for o in todays)}"
            f" · 미확인 {sum(o.status == O.UNKNOWN for o in todays)} · **LOST {len(lost)}**",
        ]
        if account is not None:
            lines.append(
                f"- 계좌: 현금 {account.cash:,.0f} · 보유평가 {account.holdings_value:,.0f} · 총평가 {account.total_eval:,.0f}"
            )
            lines.append(
                f"- 장부↔잔고 대조: **불일치 {reconcile['mismatch_count']}건**"
                + (f" {reconcile['mismatch']}" if reconcile["mismatch"] else "")
                + (f" · 봇 범위 밖 보유 {reconcile['outside_bot']}" if reconcile["outside_bot"] else "")
            )
        else:
            lines.append(f"- 계좌: **잔고 조회 실패** — {acct_err}")
        if cycle_log and cycle_log.get("errors"):
            lines.append(f"- 사이클 오류: {cycle_log['errors']}")
        lines += [
            "",
            "| client_order_id | 종목 | 방향 | 수량 | 지정가 | 상태 | 체결 | 평균가 | 슬리피지% | 출처 |",
            "|---|---|---|---:|---:|---|---:|---:|---:|---|",
        ]
        for o in todays:
            lines.append(
                f"| {o.client_order_id} | {o.symbol} {o.name} | {o.side} | {o.qty} | {o.limit_price or 0:,.0f} | {o.status} |"
                f" {o.filled_qty} | {(o.avg_fill_price or 0):,.0f} | {'' if o.slippage_pct is None else f'{o.slippage_pct:+.3f}'} |"
                f" {o.fill_source or ''} |"
            )
        if alerts:
            lines += [
                "",
                "## 알림",
                *[f"- {a['time'][11:19]} [{a['detail'].get('kind')}] {a['detail'].get('message')}" for a in alerts],
            ]
        lines += ["", "## 진행 기록", *[f"- {x}" for x in self.log]]
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        path = self.reports_dir / f"daily-{day}.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.reports_dir / f"daily-{day}.json").write_text(
            json.dumps(
                {
                    "date": day,
                    "orders": [o.to_dict() for o in todays],
                    "reconcile": reconcile,
                    "lost": len(lost),
                    "account_error": acct_err,
                },
                ensure_ascii=False,
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
        return {"path": path, "reconcile": reconcile, "lost": len(lost)}


__all__ = ["RunDay"]
