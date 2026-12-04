"""`qts strategy validate` (PRD F-S3) — 백테스트 → 합격 기준 판정 → 통과하면 approved 버전 저장.

판정(모두 통과해야 합격, 스펙 acceptance):
  max_mdd_pct         |MDD| × 100 ≤ 기준
  min_trades          청산까지 끝난 거래(왕복) 수 ≥ 기준
  min_cagr_pct        CAGR × 100 ≥ 기준
  must_beat_baseline  최종 자산 > 같은 종목·같은 비용의 동일가중 Buy&Hold 최종 자산 (켜져 있을 때만)
지표 값이 없으면(None) 그 항목은 불합격.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from ..backtest.costs import CostSettings, load_costs
from ..backtest.data import load_inputs, warmup_days_for
from ..backtest.engine import ENGINE_VERSION, BacktestParams, BacktestResult, run_backtest
from ..backtest.runs import save_run
from .signal import build_spec_signals
from .spec import Acceptance, BacktestRecord, StrategySpec, save_approved


@dataclass
class Verdict:
    passed: bool
    checks: list[dict]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": self.checks}


def judge(metrics: dict, acceptance: Acceptance) -> Verdict:
    eq = metrics.get("equity") or {}
    tr = metrics.get("trades") or {}
    base = metrics.get("baseline_buy_and_hold") or {}
    checks = []

    mdd = eq.get("mdd")
    mdd_pct = None if mdd is None else round(abs(mdd) * 100, 4)
    checks.append(
        {
            "name": "max_mdd_pct",
            "value": mdd_pct,
            "threshold": acceptance.max_mdd_pct,
            "ok": mdd_pct is not None and mdd_pct <= acceptance.max_mdd_pct,
        }
    )
    trades = tr.get("trades")
    checks.append(
        {
            "name": "min_trades",
            "value": trades,
            "threshold": acceptance.min_trades,
            "ok": trades is not None and trades >= acceptance.min_trades,
        }
    )
    cagr = eq.get("cagr")
    cagr_pct = None if cagr is None else round(cagr * 100, 4)
    checks.append(
        {
            "name": "min_cagr_pct",
            "value": cagr_pct,
            "threshold": acceptance.min_cagr_pct,
            "ok": cagr_pct is not None and cagr_pct >= acceptance.min_cagr_pct,
        }
    )
    if acceptance.must_beat_baseline:
        fe, be = metrics.get("final_equity"), base.get("final_equity")
        ok = fe is not None and be is not None and Decimal(str(fe)) > Decimal(str(be))
        checks.append({"name": "must_beat_baseline", "value": fe, "threshold": be, "ok": ok})
    return Verdict(all(c["ok"] for c in checks), checks)


@dataclass
class ValidationReport:
    spec: StrategySpec
    result: BacktestResult
    verdict: Verdict
    record: BacktestRecord
    run_dir: Path | None = None
    saved_path: Path | None = None
    saved_spec: StrategySpec | None = None
    notes: list[str] = field(default_factory=list)


def validate_spec(
    spec: StrategySpec,
    settings,
    start,
    end,
    *,
    inputs: tuple | None = None,
    costs: CostSettings | None = None,
    runs_root: Path | None = None,
    spec_root: Path | None = None,
    save_run_files: bool = True,
    save_spec: bool = True,
) -> ValidationReport:
    """스펙 백테스트 → 판정 → (합격 + save_spec) approved 저장. inputs=(panel, calendar, notes) 로 데이터 주입 가능."""
    costs = costs or load_costs(settings.costs_path)
    if inputs is None:
        warm = warmup_days_for(spec.lookback_bars())
        inputs = load_inputs(settings, spec.universe, start, end, warmup_days=warm)
        inputs = (inputs[0], inputs[1], [*inputs[2], f"워밍업 {warm}일(스펙 lookback {spec.lookback_bars()}봉)"])
    panel, calendar, notes = inputs
    panel = panel.select(spec.universe)
    state, score = build_spec_signals(panel, spec, strict=True)
    spec_dict = spec.to_dict()
    params = BacktestParams.from_settings(settings, spec_dict)
    result = run_backtest(state, panel, spec_dict, costs, start, end, params=params, calendar=calendar, scores=score)
    result.warnings[:0] = notes
    verdict = judge(result.metrics, spec.acceptance)

    run_dir = None
    if save_run_files:
        run_dir = save_run(
            result,
            spec.definition() | {"strategy_id": spec.id, "checksum": spec.compute_checksum()},
            costs,
            panel,
            run_root=runs_root,
            extra_config={
                "market_data_source": settings.market_data_source,
                "notes": notes,
                "verdict": verdict.to_dict(),
            },
        )
    record = BacktestRecord(
        period={"start": result.start.isoformat(), "end": result.end.isoformat(), "bars": len(result.equity)},
        engine=ENGINE_VERSION,
        metrics=result.metrics,
        verdict=verdict.to_dict(),
        run_id=run_dir.name if run_dir else None,
        data_source=settings.market_data_source,
        data_hash=panel.data_hash(),
        params=params.to_dict(),
        warnings=list(result.warnings),
    )
    report = ValidationReport(spec, result, verdict, record, run_dir=run_dir, notes=list(notes))
    if verdict.passed and save_spec:
        report.saved_spec, report.saved_path = save_approved(spec, record, spec_root)
    return report
