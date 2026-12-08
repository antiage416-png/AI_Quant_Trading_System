"""B5-A: SHAP 설명·차트 모양·뉴스 감성·리밸런싱 도구."""

from __future__ import annotations

import json
import random
from datetime import timedelta

import pytest

from qchat.app import advisor_agent
from qchat.config import ChatConfig
from qchat.engine.checks import find_solicitation
from qchat.engine.context import ServerContext
from qchat.engine.tools import execute
from qchat.eval import mock_trading_db as M
from qchat.eval.advisor import mock_trading
from qchat.llm.base import ToolCall
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.tools.advisor import build_registry, patterns
from qchat.tools.advisor.data import TradingData
from qts.store import queries as Q

CTX = ServerContext.for_bot(M.USER, "s", "advisor")


@pytest.fixture(scope="module")
def td(tmp_path_factory):
    return mock_trading(tmp_path_factory.mktemp("mock") / "qts.db")


def call(td, name, ctx=CTX, **args):
    return execute(build_registry(td, lambda: None), ctx, ToolCall("1", name, args))


def ask(td, script, q):
    return advisor_agent(FakeLLMClient(script), ChatConfig(), td, lambda: None).run(
        CTX, [{"role": "user", "content": q}]
    )


# ── SHAP ────────────────────────────────────────────────────────────────
def test_shap_top5_and_wording(td):
    d = call(td, "explain_signal", symbol="한미반도체")["data"]["model_explanation"]
    assert len(d["top"]) == 5 and all(t["feature"] and t["text"] for t in d["top"])
    assert "모델 판단 요인" in d["note"]


def test_shap_answer_must_say_model_factor(td):
    cid = M.cycle_id(9)
    bad = f"20일 수익률 12.3%가 예측을 높였습니다 (사이클 {cid})."
    good = f"모델 판단 요인은 20일 수익률 12.3%로, 예측을 높였습니다. 주가 전망은 아닙니다 (사이클 {cid})."
    r = ask(td, [tool_turn(("explain_signal", {"symbol": "한미반도체"})), text_turn(bad), text_turn(good)], "왜 샀어?")
    assert (r.answer, r.check) == (good, "regenerated")


# ── 차트 ────────────────────────────────────────────────────────────────
def _candles(n=200, seed=1):
    rng, price, out = random.Random(seed), 10_000.0, []
    for i in range(n):
        o = price * (1 + rng.gauss(0, 0.012))
        c = o * (1 + rng.gauss(0, 0.015))
        bar = {"open": o, "close": c, "high": max(o, c) * 1.004, "low": min(o, c) * 0.996}
        out.append({"time": 1_700_000_000 + i * 86_400, "volume": rng.randint(1, 100)} | bar)
        price = c
    return out


def test_patterns_do_not_look_ahead():
    """캔들 모양과 사건은 그날까지의 봉만으로 정해진다(접두사 불변)."""
    df = patterns.frame(_candles())
    seen = 0
    for i in range(70, len(df)):
        cut = df.iloc[: i + 1].reset_index(drop=True)
        assert patterns.candle_shapes(cut, i) == patterns.candle_shapes(df, i)
        seen += len(patterns.candle_shapes(df, i))
    assert seen > 20
    changed = df.copy()
    changed.loc[100:, ["open", "high", "low", "close"]] *= 3
    assert patterns.events(df.iloc[:100]) == patterns.events(changed.iloc[:100])


def test_gap_filled_is_marked_hindsight():
    def bars(last_low):
        out = [{"time": 1_700_000_000 + i * 86_400, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1} for i in range(68)]  # fmt: skip
        t = out[-1]["time"]
        out.append({"time": t + 86_400, "open": 105, "high": 107, "low": 104, "close": 106, "volume": 1})
        return out + [{"time": t + 2 * 86_400, "open": 106, "high": 107, "low": last_low, "close": 106, "volume": 1}]

    for low, filled in ((100, True), (103, False)):
        g = patterns.summarize(bars(low))["gaps"]
        assert [(x["name"], x["gap_pct"], x["filled"]) for x in g] == [("갭 상승", 5.0, filled)]
        assert "사후 판정" in g[0]["filled_note"]


def test_chart_tool(td):
    r = call(td, "get_chart_patterns", symbol="한미반도체")
    d = r["data"]
    assert r["asof"] == d["price_date"] == "2026-12-04" and r["source"]["market"] == "fixture"
    assert d["candle_patterns"][0]["name"] == "도지" and d["levels"]["support"]["price"] < d["close"]
    assert find_solicitation(json.dumps(r, ensure_ascii=False)) is None
    assert "전망이나 매매 신호가 아닙니다" in r["summary"] and "stale_warning" not in d


def test_unfinished_bar_is_ignored(td):
    t = TradingData(td.db_path, clock=lambda: M.NOW.replace(hour=11), candles=M.candles)
    assert call(t, "get_chart_patterns", symbol="한미반도체")["data"]["price_date"] == "2026-12-03"


def test_chart_warns_on_mock_old_or_missing_prices(td):
    t = TradingData(td.db_path, clock=lambda: M.NOW, candles=lambda s: M.candles(s) | {"source": "mock"})
    assert "가짜 시세" in call(t, "get_chart_patterns", symbol="한미반도체")["summary"]
    t = TradingData(td.db_path, clock=lambda: M.NOW + timedelta(days=7), candles=M.candles)
    assert "stale_warning" in call(t, "get_chart_patterns", symbol="한미반도체")["data"]
    t = TradingData(td.db_path, clock=lambda: M.NOW, candles=lambda s: {"candles": [], "source": "yahoo"})
    assert call(t, "get_chart_patterns", symbol="한미반도체")["data"] is None


def test_default_candles_never_use_kis(td, monkeypatch):
    import qts.data.market_data as md

    made = {}

    class Fake:
        def __init__(self, settings, kis_client="기본"):
            made["kis"] = kis_client

        def daily_candles(self, symbol):
            return M.candles(symbol)

    monkeypatch.setattr(md, "MarketData", Fake)
    t = TradingData(td.db_path, clock=lambda: M.NOW)
    assert call(t, "get_chart_patterns", symbol="한미반도체")["data"] and made == {"kis": None}


def test_filled_gap_answer_must_say_hindsight(td):
    find = tool_turn(("get_chart_patterns", {"symbol": "한미반도체"}))
    good = "갭 상승 3.62%가 있었고 갭은 메워지지 않았습니다(사후 판정)."
    r = ask(td, [find, text_turn("갭이 메워지지 않았습니다."), text_turn(good)], "갭 메워졌어?")
    assert (r.answer, r.check) == (good, "regenerated")


# ── 뉴스 ────────────────────────────────────────────────────────────────
def test_news_without_records(td):
    r = call(td, "get_news_sentiment", symbol="삼성전자")
    assert r["data"] is None and "기록이 없습니다" in r["summary"]


@pytest.mark.parametrize(("hours", "stale"), [(71, False), (72, False), (73, True)])
def test_news_stale_after_72_hours(td, monkeypatch, hours, stale):
    at = (M.NOW - timedelta(hours=hours)).isoformat()
    row = {"date": "2026-12-01", "score": 0.12345, "n": 14, "model": "m", "collected_at": at}
    monkeypatch.setattr(Q, "news_sentiment", lambda db, s: [row], raising=False)
    r = call(td, "get_news_sentiment", symbol="삼성전자")
    d = r["data"]
    assert (d["n"], d["days"][0]["score"], d["collected_at"]) == (14, 0.123, at)
    assert ("stale_warning" in d) == stale and "주가 전망이 아니" in d["note"]


# ── 리밸런싱 ────────────────────────────────────────────────────────────
def test_rebalance_history(td):
    rows = call(td, "get_rebalance_history")["data"]
    assert [(r["status"], r["max_drift_pct"]) for r in rows] == [("proposed", 6.3), ("done", 31)]
    w = {x["name"]: x for x in rows[0]["weights"]}
    assert w["NAVER"]["target_pct"] == 37 and w["NAVER"]["after_pct"] is None and "현금" in w
    assert {x["name"]: x["after_pct"] for x in rows[1]["weights"]}["삼성전자"] == 58.4
    assert len(call(td, "get_rebalance_history", n=1)["data"]) == 1
    assert "error" in call(td, "get_rebalance_history", n=21)


def test_rebalance_of_other_user_is_hidden(td):
    r = call(td, "get_rebalance_history", ctx=ServerContext.for_bot("남", "s", "advisor"))
    assert r["data"] == [] and "없습니다" in r["summary"]
