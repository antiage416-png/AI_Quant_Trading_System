"""`qts strategy scan` — 여러 전략 비교(네트워크 없음, 합성 시세)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pytest

from qts.backtest.data import weekday_calendar
from qts.cli import main
from qts.config import Settings
from qts.data.panel import mock_panel
from qts.strategy import scan
from qts.strategy import spec as S

SYMS = ["005930.KS", "000660.KS", "035420.KS"]
LENIENT = {"max_mdd_pct": 100, "min_trades": 1, "min_cagr_pct": -100, "must_beat_baseline": False}


def _spec(sid, **kw):
    base = {"universe": SYMS, "entry": "sma(close, 5) > sma(close, 20)", "exit": "sma(close, 5) < sma(close, 20)"}
    return S.StrategySpec.model_validate({"id": sid} | base | kw)


def _inputs():
    cal = weekday_calendar(2023, 2024)
    return mock_panel(SYMS, cal.trading_days("2023-06-01", "2024-12-30")), cal, []


def test_load_periods(tmp_path):
    f = tmp_path / "p.json"
    f.write_text('{"periods": [{"name": "a", "start": "2024-01-02", "end": null}]}', encoding="utf-8")
    assert scan.load_periods(f, today=date(2026, 12, 7))[0]["end"] == "2026-12-06"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        scan.load_periods(f)
    assert len(scan.load_periods()) >= 2  # 배포 설정은 두 구간 이상


def test_scan_drops_late_listing_and_ranks(tmp_path):
    s = replace(Settings.from_env(), data_dir=tmp_path, market_data_source="mock")
    panel, cal, notes = _inputs()
    late = panel.close.index < "2024-11-01"
    for f in ("open", "high", "low", "close", "volume"):
        frame = getattr(panel, f).astype(float)
        frame.loc[late, SYMS[2]] = float("nan")
        panel = replace(panel, **{f: frame})
    good = _spec("good", acceptance=LENIENT)
    bad = _spec("bad", acceptance={"min_trades": 100000})
    only_late = _spec("only-late", universe=[SYMS[2]])
    specs = [bad, only_late, good]
    p = scan.scan_period(
        specs, s, {"name": "x", "start": "2024-01-02", "end": "2024-12-30"}, inputs=(panel, cal, notes)
    )
    assert p.symbols == 2 and any("상장" in n for n in p.notes)
    assert p.rows["good"]["passed"] and not p.rows["bad"]["passed"] and "거래 수" in p.rows["bad"]["failed"]
    assert "error" in p.rows["only-late"]
    assert scan.ranked_ids(specs, [p]) == ["good", "bad", "only-late"]
    md = scan.to_markdown(specs, [p], 1e7)
    assert "| good |" in md and "1/1" in md and "오류" in md


def test_cli_scan_saves_report_but_never_approves(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MARKET_DATA_SOURCE", "mock")
    before = [(r["id"], r["version"]) for r in S.list_specs()]
    args = ["strategy", "scan", "rsi2-pullback", "triple-ma", "--start", "2024-01-02", "--end", "2024-12-30"]
    assert main([*args, "--runs-dir", str(tmp_path / "runs"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data[0]["rows"]) == {"rsi2-pullback", "triple-ma"}
    assert list((tmp_path / "runs").glob("*-strategy-scan/scan.md"))
    assert [(r["id"], r["version"]) for r in S.list_specs()] == before
    assert main(["strategy", "scan", "no-such", "--no-save"]) == 1
    assert main(["strategy", "scan", "--start", "2024-01-02"]) == 2
