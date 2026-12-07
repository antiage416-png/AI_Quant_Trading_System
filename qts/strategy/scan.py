"""`qts strategy scan` — 여러 스펙을 같은 구간·같은 시세로 백테스트해 한 표로 비교한다.

비교만 한다: approved 저장은 하지 않으며(F-S3), 쓰려면 `qts strategy validate <id>` 로 따로 승인한다.
구간은 config/strategy_scan.json. 여러 전략을 같은 구간에서 시험하면 우연히 합격하는 것이 섞이므로,
한 구간의 최고 성적이 아니라 **모든 구간 합격** 여부를 먼저 본다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from ..backtest.costs import load_costs
from ..backtest.data import load_inputs, warmup_days_for
from ..config import BASE_DIR
from ..ml.pipeline import backtest_window
from .spec import StrategySpec
from .validate import validate_spec

SCAN_CONFIG = BASE_DIR / "config" / "strategy_scan.json"
CHECK_LABELS = {"max_mdd_pct": "MDD", "min_trades": "거래 수", "min_cagr_pct": "CAGR", "must_beat_baseline": "B&H"}


@dataclass
class PeriodScan:
    name: str
    start: date
    end: date
    symbols: int
    notes: list[str]
    rows: dict[str, dict] = field(default_factory=dict)  # spec id → 결과


def load_periods(path: Path | None = None, today: date | None = None) -> list[dict]:
    data = json.loads((path or SCAN_CONFIG).read_text(encoding="utf-8"))
    yesterday = ((today or date.today()) - timedelta(days=1)).isoformat()
    periods = [{**p, "end": p.get("end") or yesterday} for p in data.get("periods") or []]
    if not periods:
        raise ValueError("config/strategy_scan.json 에 periods 가 없습니다.")
    return periods


def scan_period(specs: list[StrategySpec], settings, period: dict, *, inputs: tuple | None = None) -> PeriodScan:
    """한 구간에서 모든 스펙을 백테스트. 시세가 끊기는 종목은 구간에서 빼고 메모에 남긴다."""
    symbols = list(dict.fromkeys(s for spec in specs for s in spec.universe))
    if inputs is None:
        warm = max(warmup_days_for(spec.lookback_bars()) for spec in specs)
        inputs = load_inputs(settings, symbols, period["start"], period["end"], warmup_days=warm)
    panel, calendar, _ = inputs
    start, end, usable, notes = backtest_window(panel, calendar, symbols, period["start"], period["end"])
    out = PeriodScan(period["name"], start, end, len(usable), notes)
    costs = load_costs(settings.costs_path)
    for spec in specs:
        sub = spec.model_copy(update={"universe": [s for s in spec.universe if s in usable]})
        if not sub.universe:
            out.rows[spec.id] = {"error": "구간에 시세가 있는 종목이 없음"}
            continue
        try:
            rep = validate_spec(
                sub, settings, start, end, inputs=inputs, costs=costs, save_run_files=False, save_spec=False
            )
        except ValueError as exc:  # DataMissingError 포함 — 한 전략의 오류로 전체 비교를 멈추지 않는다
            out.rows[spec.id] = {"error": str(exc)}
            continue
        m = rep.result.metrics
        out.rows[spec.id] = {
            "passed": rep.verdict.passed,
            "failed": [CHECK_LABELS.get(c["name"], c["name"]) for c in rep.verdict.checks if not c["ok"]],
            "cagr": m["equity"]["cagr"],
            "mdd": m["equity"]["mdd"],
            "sharpe": m["equity"]["sharpe"],
            "trades": m["trades"]["trades"],
            "final_equity": str(m["final_equity"]),
            "baseline": str(m["baseline_buy_and_hold"]["final_equity"]),
        }
    return out


def pass_count(scans: list[PeriodScan], spec_id: str) -> int:
    return sum(bool(p.rows[spec_id].get("passed")) for p in scans)


def ranked_ids(specs: list[StrategySpec], scans: list[PeriodScan]) -> list[str]:
    """합격 구간 수 → 구간 중 최저 샤프 순(한 구간만 좋은 전략이 위로 오지 않게)."""

    def key(spec):
        sharpes = [p.rows[spec.id].get("sharpe") for p in scans]
        worst = min((-99.0 if x is None else x) for x in sharpes)
        return (-pass_count(scans, spec.id), -worst, spec.id)

    return [s.id for s in sorted(specs, key=key)]


def _pct(v) -> str:
    return "-" if v is None else f"{v * 100:+.1f}%"


def to_markdown(specs: list[StrategySpec], scans: list[PeriodScan], budget: float) -> str:
    by_id = {s.id: s for s in specs}
    lines = [f"# 전략 비교 ({len(specs)}개)", "", f"1회 예산 {budget:,.0f}원. 정렬: 합격 구간 수 → 최저 샤프.", ""]
    lines += [
        "> 여러 전략을 같은 구간에서 시험했으므로 우연히 합격한 것이 섞일 수 있다. "
        "유니버스가 현재 종목 목록이라 과거 구간은 생존 편향도 있다.",
        "",
    ]
    for p in scans:
        base = next((r["baseline"] for r in p.rows.values() if "baseline" in r), None)
        bh = f", B&H 최종 {float(base):,.0f}원" if base else ""
        lines.append(f"- **{p.name}**: {p.start} ~ {p.end}, {p.symbols}종목{bh}")
        lines += [f"  - {n}" for n in p.notes]
    head = ["전략", "이름", "합격 구간"]
    for p in scans:
        head += [f"{p.name} 판정", "CAGR", "MDD", "샤프", "거래"]
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for sid in ranked_ids(specs, scans):
        cells = [sid, by_id[sid].name or "", f"{pass_count(scans, sid)}/{len(scans)}"]
        for p in scans:
            r = p.rows[sid]
            if "error" in r:
                cells += [f"오류: {r['error']}".replace("|", "/"), "-", "-", "-", "-"]
                continue
            sharpe = "-" if r["sharpe"] is None else f"{r['sharpe']:.2f}"
            verdict = "합격" if r["passed"] else "미달: " + "·".join(r["failed"])
            cells += [verdict, _pct(r["cagr"]), _pct(r["mdd"]), sharpe, str(r["trades"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_dict(scans: list[PeriodScan]) -> list[dict]:
    return [
        {
            "name": p.name,
            "start": p.start.isoformat(),
            "end": p.end.isoformat(),
            "symbols": p.symbols,
            "notes": p.notes,
            "rows": p.rows,
        }
        for p in scans
    ]
