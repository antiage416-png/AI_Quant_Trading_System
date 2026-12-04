"""백테스트 결과 저장 (PRD F-B7) — `runs/{run_id}/` 에 재현에 필요한 것을 모두 남긴다.

config.json   파라미터·비용 설정·구간·종목·엔진 버전·spec checksum·데이터 해시·생성 시각
metrics.json  전략·기준선 지표 (시각 같은 실행마다 바뀌는 값은 넣지 않는다 → 같은 입력이면 같은 파일)
trades.csv    모든 주문(filled / cancelled / skipped)
round_trips.csv  청산까지 끝난 거래
equity.csv    일별 현금·평가액·자산 (기준선 자산 열 포함)
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from ..config import BASE_DIR
from ..data.panel import PricePanel
from .costs import CostSettings
from .engine import ENGINE_VERSION, BacktestResult


def spec_checksum(spec: dict | None) -> str:
    """전략 스펙의 sha256(앞 16자). 키 순서와 무관하게 같은 내용이면 같은 값."""
    if not spec:
        return "none"
    canonical = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _costs_dict(costs: CostSettings) -> dict:
    return {
        "broker": costs.broker,
        "commission_rate": str(costs.commission_rate),
        "slippage_rate": str(costs.slippage_rate),
        "sell_tax_by_year": {
            str(y): {m: str(r) for m, r in t.items()} for y, t in sorted(costs.sell_tax_by_year.items())
        },
        "rounding": costs.rounding,
    }


def _plain(value):
    if isinstance(value, Decimal):
        return format(value, "f")
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _plain(row.get(k)) for k in fields})


ORDER_FIELDS = [
    "date",
    "signal_date",
    "symbol",
    "side",
    "reason",
    "status",
    "note",
    "qty",
    "base_price",
    "fill_price",
    "amount",
    "fee",
    "tax",
    "slippage",
    "cash_change",
    "cash_after",
]
TRIP_FIELDS = [
    "symbol",
    "entry_date",
    "exit_date",
    "qty",
    "entry_price",
    "exit_price",
    "buy_fee",
    "sell_fee",
    "tax",
    "slippage",
    "pnl",
    "return_pct",
    "holding_days",
    "exit_reason",
]


def save_run(
    result: BacktestResult,
    spec: dict | None,
    costs: CostSettings,
    prices: PricePanel,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
    extra_config: dict | None = None,
) -> Path:
    s_sum = spec_checksum(spec)
    d_hash = prices.select(result.symbols).data_hash()
    if run_id is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        spec_id = (spec or {}).get("strategy_id") or (spec or {}).get("id") or "indicator-default"
        run_id = f"{stamp}-{spec_id}-{d_hash[:6]}"
    root = Path(run_root) if run_root else BASE_DIR / "runs"
    out = root / run_id
    n = 1
    while out.exists():  # 같은 초에 다시 돌려도 덮어쓰지 않는다
        n += 1
        out = root / f"{run_id}-{n}"
    out.mkdir(parents=True)

    config = {
        "run_id": out.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "engine": ENGINE_VERSION,
        "period": {"start": result.start.isoformat(), "end": result.end.isoformat()},
        "symbols": result.symbols,
        "params": result.params.to_dict(),
        "costs": _costs_dict(costs),
        "spec": spec,
        "spec_checksum": s_sum,
        "data_hash": d_hash,
        "warnings": result.warnings,
        **(extra_config or {}),
    }
    metrics = {"spec_checksum": s_sum, "data_hash": d_hash, **result.metrics}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=_plain) + "\n", "utf-8")
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True, default=_plain) + "\n", "utf-8"
    )
    _write_csv(out / "trades.csv", result.orders, ORDER_FIELDS)
    _write_csv(out / "round_trips.csv", result.round_trips, TRIP_FIELDS)
    eq_rows = result.equity.to_dict("records")
    if result.baseline is not None:
        for row, b in zip(eq_rows, result.baseline.equity["equity"], strict=True):
            row["baseline_equity"] = b
    _write_csv(
        out / "equity.csv", eq_rows, ["date", "cash", "holdings_value", "equity", "positions", "baseline_equity"]
    )
    return out
