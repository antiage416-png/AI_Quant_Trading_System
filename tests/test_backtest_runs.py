"""5년 × 31종목 성능, 재현성(같은 입력 → 같은 metrics.json), runs/ 저장물, CLI."""

from __future__ import annotations

import json
import time

import pytest

from qts import strategy
from qts.backtest.costs import load_costs
from qts.backtest.data import load_inputs, signals_for
from qts.backtest.engine import BacktestParams, run_backtest
from qts.backtest.runs import save_run, spec_checksum
from qts.cli import main
from qts.config import Settings
from qts.data.universe import QUANT_STOCKS, market_of

START, END = "2021-01-04", "2025-12-30"
SYMBOLS = [x["symbol"] for x in QUANT_STOCKS]


def full_run(spec_id="ma-cross-basic"):
    s = Settings(market_data_source="mock")
    spec = strategy.load(spec_id)
    panel, cal, notes = load_inputs(s, SYMBOLS, START, END)
    state, score = signals_for(panel, spec)
    result = run_backtest(
        state,
        panel,
        spec,
        load_costs(),
        START,
        END,
        params=BacktestParams.from_settings(s, spec),
        calendar=cal,
        scores=score,
    )
    return result, spec, panel


def test_five_years_31_symbols_under_30s(capsys):
    t0 = time.perf_counter()
    result, _, _ = full_run()
    elapsed = time.perf_counter() - t0
    with capsys.disabled():
        print(f"\n[성능] mock 5년×31종목 {result.metrics['period']['bars']}봉: {elapsed:.2f}초")
    assert len(result.symbols) == 31 and result.metrics["period"]["bars"] > 1250
    assert elapsed < 30
    assert result.metrics["trades"]["trades"] > 0


def test_same_input_same_metrics_json(tmp_path):
    outs = []
    for _ in range(2):
        result, spec, panel = full_run()
        outs.append(save_run(result, spec, load_costs(), panel, run_root=tmp_path))
    assert outs[0] != outs[1]
    for name in ("metrics.json", "trades.csv", "round_trips.csv", "equity.csv"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes(), name
    cfg = json.loads((outs[0] / "config.json").read_text(encoding="utf-8"))
    assert cfg["spec_checksum"] == spec_checksum(strategy.load("ma-cross-basic"))
    assert len(cfg["data_hash"]) == 16 and cfg["costs"]["commission_rate"] == "0.000140527"


def test_spec_checksum_ignores_key_order():
    a = {"strategy_id": "x", "version": 1, "entry": {"b": 1, "a": 2}}
    b = {"version": 1, "entry": {"a": 2, "b": 1}, "strategy_id": "x"}
    assert spec_checksum(a) == spec_checksum(b) != spec_checksum({**a, "version": 2})


def test_universe_market_field_matches_suffix():
    for stock in QUANT_STOCKS:
        assert stock["market"] == ("KOSPI" if stock["symbol"].endswith(".KS") else "KOSDAQ")
        assert market_of(stock["symbol"]) == stock["market"]


def test_cli_backtest_mock(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path / "data"))
    code = main(
        [
            "backtest",
            "--source",
            "mock",
            "--spec",
            "ma-cross-basic",
            "--start",
            "2025-01-02",
            "--end",
            "2025-06-30",
            "--symbols",
            "005930.KS",
            "000660.KS",
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "B&H" in out and "소요" in out and "합성 평일 달력" in out
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    assert {p.name for p in run_dirs[0].iterdir()} == {
        "config.json",
        "metrics.json",
        "trades.csv",
        "round_trips.csv",
        "equity.csv",
    }


def test_cli_backtest_unknown_spec(capsys):
    assert main(["backtest", "--source", "mock", "--spec", "nope", "--start", "2025-01-02", "--end", "2025-02-03"]) == 2


@pytest.mark.parametrize("start,end", [("2019-01-02", "2019-12-30")])
def test_cli_backtest_real_calendar_year_missing_stops(start, end, capsys, monkeypatch):
    """실데이터(yahoo)는 휴장일 미등록 연도면 시세를 받기 전에 중단한다(네트워크 사용 안 함)."""
    assert main(["backtest", "--source", "yahoo", "--start", start, "--end", end, "--no-save"]) == 1
    assert "등록되지 않았습니다" in capsys.readouterr().err
