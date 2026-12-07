"""전략 스펙(M2) — 스키마·checksum·버전 저장·합격 판정·구 스펙 변환 동치·Pine 내보내기."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from qts import strategy as legacy
from qts.backtest.data import weekday_calendar
from qts.cli import main
from qts.config import Settings
from qts.data.panel import mock_panel
from qts.data.universe import QUANT_STOCKS
from qts.strategy import spec as S
from qts.strategy.signal import build_spec_signals
from qts.strategy.signals import build_signals
from qts.strategy.validate import judge, validate_spec

SYMBOLS = [s["symbol"] for s in QUANT_STOCKS]
DRAFTS = sorted(p.stem for p in (S.SPEC_ROOT / "drafts").glob("*.json"))
BASE = {
    "id": "unit-spec",
    "universe": ["005930.KS", "000660.KS"],
    "entry": "rsi(close, 14) < 35 and close > sma(close, 200)",
    "exit": "rsi(close, 14) > 65 or close < sma(close, 200) * 0.97",
}


def _spec(**kw) -> S.StrategySpec:
    return S.StrategySpec.model_validate(BASE | kw)


# ── 스키마 ──


def test_drafts_parse():
    assert len(DRAFTS) == 21  # ma-cross-basic + 선택 가능한 전략 20개
    for sid in DRAFTS:
        spec = S.load_spec(S.draft_path(sid))
        assert spec.status == "draft" and spec.checksum == spec.compute_checksum()
        assert spec.universe == SYMBOLS


def test_prd_example_fields_and_defaults():
    spec = _spec()
    assert spec.ml.use == "rank" and spec.ml.effective_use == "off"
    assert spec.acceptance.model_dump() == {
        "max_mdd_pct": 20.0,
        "min_trades": 30,
        "min_cagr_pct": 0.0,
        "must_beat_baseline": True,
    }
    assert spec.to_dict()["strategy_id"] == "unit-spec"


@pytest.mark.parametrize(
    "bad",
    [
        {"universe": ["999999.KS"]},  # 유니버스 밖
        {"universe": []},
        {"universe": ["005930.KS", "005930.KS"]},
        {"entry": "close.shift(-1) > 0"},  # 금지 문법
        {"exit": "shift(close, k) > 0", "params": {"k": -1}},  # params 음수 shift
        {"entry": "ml_score > 0.5"},  # 예약어
        {"stops": {"take_profit_pct": 5}},  # 엔진 미지원
        {"ml": {"enabled": True, "use": "off"}},  # 켜 놓고 off 는 모순
        {"id": "drafts"},  # 예약 폴더
        {"id": "Bad ID"},
        {"unknown_field": 1},  # 오타 방지
        {"status": "live"},
        {"acceptance": {"max_mdd_pct": 0}},
    ],
)
def test_schema_rejects(bad):
    with pytest.raises(S.SpecError):
        S.parse_spec(BASE | bad)


def test_checksum_tracks_definition_only():
    a = _spec()
    assert a.compute_checksum() == _spec(description="설명만 다름", name="x").compute_checksum()
    assert a.compute_checksum() != _spec(entry="rsi(close, 14) < 30").compute_checksum()
    assert a.compute_checksum() != _spec(acceptance={"min_trades": 10}).compute_checksum()
    assert len(a.compute_checksum()) == 16


# ── 버전 저장 ──


def _record(passed=True):
    return {"period": {"start": "2025-01-02"}, "engine": "qts-1", "metrics": {}, "verdict": {"passed": passed}}


def test_save_approved_versions_and_retire(tmp_path):
    spec = _spec()
    with pytest.raises(S.SpecError):
        S.save_approved(spec, _record(passed=False), tmp_path)
    v1, p1 = S.save_approved(spec, _record(), tmp_path)
    v2, p2 = S.save_approved(spec, _record(), tmp_path)
    assert (v1.version, v2.version) == (1, 2) and p1.name == "v1.json" and p2.parent == tmp_path / "unit-spec"
    assert v1.status == "approved" and v1.checksum == spec.compute_checksum() and v1.approved_at
    assert S.latest_approved("unit-spec", tmp_path).version == 2
    S.retire("unit-spec", 2, tmp_path)
    assert S.load_version("unit-spec", 2, tmp_path).status == "retired"
    assert S.latest_approved("unit-spec", tmp_path).version == 1  # retired 는 실매매에 쓰지 않는다
    with pytest.raises(S.SpecError):
        S.retire("unit-spec", 2, tmp_path)
    assert S.resolve("unit-spec@v2", tmp_path).status == "retired"
    assert S.resolve("unit-spec", tmp_path).version == 1


def test_tampered_approved_file_rejected(tmp_path):
    _, path = S.save_approved(_spec(), _record(), tmp_path)
    data = json.loads(path.read_text("utf-8"))
    data["entry"] = "close > 0"  # 저장된 버전의 규칙을 손으로 바꿈
    path.write_text(json.dumps(data), "utf-8")
    with pytest.raises(S.SpecError, match="checksum"):
        S.load_spec(path)
    with pytest.raises(S.SpecError):
        S.latest_approved("unit-spec", tmp_path)  # 실매매 경로도 고친 파일을 쓰지 않는다


# ── 합격 판정 ──


def _metrics(mdd=-0.1, trades=40, cagr=0.05, fe="11000000", be="10500000"):
    return {
        "final_equity": fe,
        "equity": {"mdd": mdd, "cagr": cagr},
        "trades": {"trades": trades},
        "baseline_buy_and_hold": {"final_equity": be},
    }


def test_judge():
    acc = _spec().acceptance
    assert judge(_metrics(), acc).passed
    for kw, name in [
        ({"mdd": -0.25}, "max_mdd_pct"),
        ({"trades": 29}, "min_trades"),
        ({"cagr": -0.01}, "min_cagr_pct"),
        ({"fe": "10000000"}, "must_beat_baseline"),
        ({"cagr": None}, "min_cagr_pct"),  # 지표 없음 = 불합격
    ]:
        v = judge(_metrics(**kw), acc)
        assert not v.passed and [c["name"] for c in v.checks if not c["ok"]] == [name]
    assert judge(_metrics(mdd=-0.2), acc).passed  # 경계값 포함
    off = _spec(acceptance={"must_beat_baseline": False}).acceptance
    assert judge(_metrics(fe="1"), off).passed


def _mock_inputs(symbols, start="2024-01-02", end="2025-06-30"):
    cal = weekday_calendar(2023, 2025)
    days = cal.trading_days("2023-06-01", end)
    return mock_panel(symbols, days), cal, ["mock"]


def _settings(tmp_path):
    return replace(Settings.from_env(), data_dir=tmp_path, market_data_source="mock", initial_capital=10_000_000.0)


def test_validate_saves_only_when_passed(tmp_path):
    lenient = _spec(
        id="lenient",
        universe=SYMBOLS[:5],
        entry="sma(close, 5) > sma(close, 20)",
        exit="sma(close, 5) < sma(close, 20)",
        acceptance={"max_mdd_pct": 100, "min_trades": 1, "min_cagr_pct": -100, "must_beat_baseline": False},
    )
    strict = lenient.model_copy(update={"id": "strict"})
    strict = S.StrategySpec.model_validate(strict.model_dump() | {"acceptance": {"min_trades": 100000}})
    s = _settings(tmp_path)
    inputs = _mock_inputs(SYMBOLS[:5])
    ok = validate_spec(
        lenient, s, "2024-01-02", "2025-06-30", inputs=inputs, runs_root=tmp_path / "runs", spec_root=tmp_path / "st"
    )
    assert ok.verdict.passed and ok.saved_path == tmp_path / "st" / "lenient" / "v1.json"
    saved = S.load_spec(ok.saved_path)
    assert saved.backtest_result.run_id == ok.run_dir.name and saved.backtest_result.engine == "qts-2"
    assert saved.backtest_result.verdict["passed"] is True
    assert json.loads((ok.run_dir / "config.json").read_text())["spec_checksum"]
    bad = validate_spec(
        strict, s, "2024-01-02", "2025-06-30", inputs=inputs, save_run_files=False, spec_root=tmp_path / "st"
    )
    assert not bad.verdict.passed and bad.saved_path is None and S.versions("strict", tmp_path / "st") == []


def test_validate_is_reproducible(tmp_path):
    spec = S.load_spec(S.draft_path("ma-cross-basic"))
    s = _settings(tmp_path)
    inputs = _mock_inputs(spec.universe)
    a = validate_spec(spec, s, "2024-01-02", "2025-06-30", inputs=inputs, save_run_files=False, save_spec=False)
    b = validate_spec(spec, s, "2024-01-02", "2025-06-30", inputs=inputs, save_run_files=False, save_spec=False)
    assert a.result.metrics == b.result.metrics and a.verdict.to_dict() == b.verdict.to_dict()


# ── 구 local-py 스펙 → 새 스펙 변환 동치 ──


@pytest.fixture(scope="module")
def panel31():
    cal = weekday_calendar(2024, 2025)
    return mock_panel(SYMBOLS, cal.trading_days("2024-01-01", "2025-12-31"))


@pytest.mark.parametrize("sid", ["ma-cross-basic", "momentum-breakout"])
def test_converted_rule_specs_match_legacy_states(panel31, sid):
    old, _ = build_signals(panel31.close, legacy.load(sid))
    new, _ = build_spec_signals(panel31, S.load_spec(S.draft_path(sid)))
    assert (old != new).to_numpy().sum() == 0


def test_converted_score_spec_is_close_to_legacy(panel31):
    """score-threshold 는 근사 변환(구 지표 소수 2자리 반올림·워밍업). 60봉 이후 상태 차이 0.1% 이하."""
    old, _ = build_signals(panel31.close, legacy.load("score-threshold"))
    new, _ = build_spec_signals(panel31, S.load_spec(S.draft_path("score-threshold")))
    diff = (old != new).iloc[60:].to_numpy()
    assert diff.sum() <= 0.001 * diff.size


def test_universe_strict_excludes_outside_symbols(panel31):
    spec = _spec(universe=SYMBOLS[:3], entry="close > 0", exit="close < 0")
    state, score = build_spec_signals(panel31, spec, strict=True)
    assert state[SYMBOLS[3:]].to_numpy().sum() == 0 and state[SYMBOLS[:3]].iloc[-1].tolist() == [1, 1, 1]
    sub = panel31.select(SYMBOLS[5:8])  # 교집합 없음: strict 면 아무것도 안 함, 아니면 구 서버처럼 전체
    assert build_spec_signals(sub, spec, strict=True)[0].to_numpy().sum() == 0
    assert build_spec_signals(sub, spec, strict=False)[0].iloc[-1].tolist() == [1, 1, 1]


# ── CLI ──


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MARKET_DATA_SOURCE", "mock")
    return tmp_path


def test_cli_validate_dry_run_and_pine(cli_env, capsys, tmp_path):
    rc = main(
        [
            "strategy",
            "validate",
            "tpl-rsi-trend",
            "--start",
            "2024-01-02",
            "--end",
            "2024-12-30",
            "--dry-run",
            "--no-save",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc in (0, 3) and out["spec"] == "tpl-rsi-trend" and out["saved"] is None
    assert {c["name"] for c in out["verdict"]["checks"]} == {
        "max_mdd_pct",
        "min_trades",
        "min_cagr_pct",
        "must_beat_baseline",
    }

    assert main(["strategy", "pine", "--all", "--out-dir", str(tmp_path / "pine")]) == 0
    files = sorted(p.stem for p in (tmp_path / "pine").glob("*.pine"))
    assert files == DRAFTS
    code = (tmp_path / "pine" / "momentum-breakout.pine").read_text()
    assert code.startswith("//@version=6") and "ta.highest((close)[1], w)" in code and 'w = input.int(20, "w")' in code
    assert "state := sell_signal ? 0 : buy_signal ? 1 : state" in code


def test_cli_hides_aggressive_flags(capsys):
    with pytest.raises(SystemExit):
        main(["cycle", "--help"])
    out = capsys.readouterr().out
    assert "--aggressive" not in out and "--signal-mode" in out
    assert Settings().aggressive_force_buy is False
