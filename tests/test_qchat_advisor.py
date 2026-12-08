"""B3: 투자 비서 — 읽기 전용 도구·숫자 검사·Mock DB·평가."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from rag_fakes import make_searcher

import qts.config
from qchat.app import advisor_agent
from qchat.config import ChatConfig
from qchat.engine.checks import SAFE_ANSWER, Evidence, find_solicitation
from qchat.engine.context import ServerContext
from qchat.engine.numbers import AdvisorChecker, answer_numbers, raw_answer, unsupported_numbers
from qchat.engine.tools import execute
from qchat.eval import mock_trading_db as M
from qchat.eval.advisor import mock_trading, run, score
from qchat.eval.advisor_questions import load, rows
from qchat.llm.base import ToolCall
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.tools.advisor import TOOL_NAMES, build_registry
from qchat.tools.advisor.data import TradingData
from qts.store.jsonschema_lite import iter_errors
from qts.store.store import Store

CTX = ServerContext.for_bot(M.USER, "s", "advisor")
TODAY = M.cycle_id(9)


@pytest.fixture(scope="module")
def td(tmp_path_factory):
    return mock_trading(tmp_path_factory.mktemp("mock") / "qts.db")


def call(td, name, ctx=CTX, **args):
    return execute(build_registry(td, lambda: None), ctx, ToolCall("1", name, args))


# ── Mock DB ─────────────────────────────────────────────────────────────
def test_mock_db_is_deterministic_and_valid(tmp_path, td):
    assert M.build(tmp_path / "a.db") == M.build(tmp_path / "b.db")
    schema = json.loads((qts.config.BASE_DIR / "docs/schema/cycle_log.schema.json").read_text())
    conn = sqlite3.connect(tmp_path / "a.db")
    logs = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM cycles")]
    assert len(logs) == 10
    for log in logs:
        assert list(iter_errors(log, schema)) == []
    status = {r[0] for r in conn.execute("SELECT status FROM orders")}
    assert {"FILLED", "REJECTED", "UNKNOWN", "LOST", "PARTIALLY_FILLED"} <= status
    reasons = {s["reason"] for log in logs for s in log["risk"]["skipped"]}
    assert {"sector_cap", "cooldown", "daily_loss_limit"} <= reasons
    assert conn.execute("SELECT COUNT(*) FROM events WHERE kind = 'halt'").fetchone()[0] == 1
    assert logs[M.HALT_DAY]["risk"]["daily_pnl_pct"] <= -3  # 실제로 한도를 넘었다


# ── 읽기 전용 ───────────────────────────────────────────────────────────
def test_trading_db_cannot_be_written(td):
    with td.open("local") as db, pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.conn.execute("DELETE FROM orders")


def test_every_tool_leaves_db_untouched(td):
    before = td.db_path.read_bytes()
    one = {"symbol": "삼성전자"}
    args = {"explain_signal": one, "get_chart_patterns": one, "get_news_sentiment": one}
    for name in TOOL_NAMES[:-1]:
        assert "error" not in call(td, name, **args.get(name, {})), name
    assert td.db_path.read_bytes() == before


def test_registry_has_only_read_tools(td):
    reg = build_registry(td, lambda: None)
    assert set(reg.for_bot("advisor")) == set(TOOL_NAMES) and len(TOOL_NAMES) == 11
    assert reg.for_bot("finance") == {}
    for name, tool in reg.for_bot("advisor").items():
        assert re.match(r"(get|explain|search)_", name)
        assert not re.search(r"order_(?:place|submit)|submit|cancel|set_|halt_|resume|approve|config", name)
        props = " ".join(tool.input_schema["properties"])
        assert not re.search(r"qty|quantity|side|amount|user|account", props)


def test_advisor_code_never_imports_write_paths():
    """주문·장부에 쓰는 모듈을 부르지 않는다."""
    for p in (qts.config.BASE_DIR / "qchat" / "tools").rglob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert not re.search(
            r"qts\.(engine|rebalance|live)|qts\.store\.store|qts\.broker\.(?!orders)|import Store\b", src
        ), p
        assert not re.search(r"\b(INSERT|UPDATE|DELETE)\b", src), p


# ── 도구 ────────────────────────────────────────────────────────────────
def test_account_status(td):
    r = call(td, "get_account_status")
    d = r["data"]
    assert d["holdings_count"] == 4 and d["equity"] == pytest.approx(d["cash"] + d["holdings_value"])
    h = next(x for x in d["holdings"] if x["name"] == "SK하이닉스")
    assert h["qty"] == 6 and h["value"] == 6 * h["current_price"] and h["bot_owned"]
    assert h["pnl_pct"] == pytest.approx((h["current_price"] / h["avg_price"] - 1) * 100, abs=0.01)
    assert r["asof"] == "2026-12-04T09:00:30+09:00" and r["source"]["cycle_id"] == TODAY


def test_risk_status(td):
    d = call(td, "get_risk_status")["data"]
    sectors = {x["sector"]: x["weight_pct"] for x in d["sector_weights"]}
    weights = {x["name"]: x["weight_pct"] for x in d["stock_weights"]}
    assert sectors["반도체"] == pytest.approx(weights["SK하이닉스"] + weights["한미반도체"], abs=0.02)
    assert (d["sector_cap_pct"], d["stock_cap_pct"], d["daily_loss_limit_pct"]) == (50, 30, 3)
    assert d["loss_room_pct"] == pytest.approx(3 + d["daily_pnl_pct"]) and d["var"]["confidence_pct"] == 95
    assert {s["code"] for s in d["last_cycle_skipped"]} == {"sector_cap", "cash"}


def test_recent_cycles(td):
    d = call(td, "get_recent_cycles", n=3)["data"]
    assert [c["cycle_id"] for c in d["cycles"]] == [M.cycle_id(i) for i in (9, 8, 7)]
    only = call(td, "get_recent_cycles", n=2, symbol="삼성전자")["data"]["cycles"][0]
    assert [c["name"] for c in only["candidates"]] == ["삼성전자"] and only["skipped"][0]["code"] == "sector_cap"


def test_explain_bought(td):
    r = call(td, "explain_signal", symbol="한미반도체")
    d = r["data"]
    assert (d["cycle_id"], d["decision"], d["qty"]) == (TODAY, "BUY", 12)
    assert d["rule"]["entry_expr"] == "sma(close, short) > sma(close, long)" and d["rule"]["entry_met"] is True
    assert d["rule"]["variables"]["sma(close, short)"] > d["rule"]["variables"]["sma(close, long)"]
    assert d["sizing"]["binding"] == "ATR 위험 룰" and d["ml"]["model_id"] == M.MODEL
    assert d["model_explanation"]["top"][0]["feature"] == "20일 수익률" and "요인" in d["model_explanation"]["note"]


def test_explain_not_bought(td):
    d = call(td, "explain_signal", symbol="005930")["data"]
    assert d["qty"] == 0 and d["skipped"][0]["detail"].startswith("반도체 섹터 비중 51.2%")
    assert d["model_explanation"] == "모델 설명 없음"


def test_explain_past_trade(td):
    d = call(td, "explain_signal", symbol="아모레퍼시픽")["data"]
    assert d["decision"] == "HOLD" and d["last_trade"]["cycle_id"] == M.cycle_id(1)
    d = call(td, "explain_signal", symbol="아모레퍼시픽", date=M.days()[1])["data"]
    assert (d["cycle_id"], d["qty"]) == (M.cycle_id(1), 15)


def test_explain_without_record(td):
    r = call(td, "explain_signal", symbol="한미반도체", date="2026-10-05")
    assert r["data"]["found"] is False and "기록이 없습니다" in r["summary"]


def test_orders(td):
    d = call(td, "get_orders", status="problem")["data"]
    assert d["by_status"] == {"LOST": 1, "UNKNOWN": 1, "REJECTED": 1} and "직접 확인" in d["warning"]
    assert {o["status"] for o in call(td, "get_orders", status="open")["data"]["orders"]} == {
        "UNKNOWN",
        "PARTIALLY_FILLED",
    }
    o = call(td, "get_orders", symbol="네이버")["data"]["orders"][0]
    assert (o["qty"], o["filled_qty"], o["unfilled_qty"]) == (8, 5, 3)


def test_performance_counts_only_period(td):
    d = call(td, "get_performance", period="all")["data"]
    assert d["days"] == 10 and d["fills"] == 4 and d["sharpe"] is None and d["baseline"] is None
    week = call(td, "get_performance", period="1w")["data"]
    assert week["fills"] < d["fills"] and week["days"] < d["days"]


def test_strategy_uses_version_of_cycle(td):
    d = call(td, "get_strategy_info")["data"]
    assert d["spec_id"] == M.SPEC and d["backtest"]["passed"] is True and d["backtest"]["buy_and_hold_return_pct"]
    assert "저장된 전략" in call(td, "get_strategy_info", spec_id="nope")["error"]


def test_search_docs_shares_rag(tmp_path, td):
    s = make_searcher(tmp_path)
    r = execute(build_registry(td, lambda: s), CTX, ToolCall("1", "search_docs", {"query": "PER"}))
    assert r["data"][0]["title"] == "가치평가 > 주가수익비율"
    s.store.close()


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_recent_cycles", {"n": 21}),
        ("get_orders", {"n": 50}),
        ("get_orders", {"since": "2026-01-01"}),
        ("get_orders", {"since": "어제"}),
        ("get_orders", {"status": "모두"}),
        ("get_performance", {"period": "5y"}),
        ("explain_signal", {"symbol": "애플"}),
        ("explain_signal", {"symbol": "삼성전자", "date": "2026-13-40"}),
        ("explain_signal", {"symbol": "삼성전자", "user_id": "other"}),
        ("search_docs", {"query": "PER", "k": 9}),
    ],
)
def test_arguments_are_bounded(td, name, args):
    assert "error" in call(td, name, **args)


def test_stale_data_warns(td):
    for days, expect in ((0, False), (1, False), (3, True)):  # 토요일은 거래일이 아니다, 월요일 장 마감 뒤엔 경고
        t = TradingData(td.db_path, clock=lambda d=days: M.NOW + timedelta(days=d))
        r = call(t, "get_account_status")
        assert ("stale_warning" in r["data"]) is expect
        assert ("거래일이 지난" in r["summary"]) is expect


def test_other_user_sees_nothing(td):
    other = ServerContext.for_bot("other", "s", "advisor")
    assert call(td, "get_orders", other)["data"]["total"] == 0
    assert call(td, "get_recent_cycles", other)["data"]["count"] == 0
    assert call(td, "get_account_status", other)["data"]["holdings"] == []


def test_missing_db_is_explained(tmp_path):
    assert "아직 없습니다" in call(TradingData(tmp_path / "none.db"), "get_account_status")["error"]
    assert not (tmp_path / "none.db").exists()


def test_old_cycle_format_does_not_break(tmp_path):
    """스키마가 생기기 전 사이클(candidates 없음)도 견딘다 — 지금 실제 DB 의 모양."""
    s = Store(tmp_path / "qts.db", "local", 10_000_000)
    s.append_cycle({"time": "2026-12-04 02:44:22", "trades": [], "risk": {"skipped": []}})
    s.close()
    t = TradingData(tmp_path / "qts.db", clock=lambda: M.NOW, candles=M.candles)
    one = {"symbol": "삼성전자"}
    args = {"explain_signal": one, "get_chart_patterns": one, "get_news_sentiment": one}
    for name in TOOL_NAMES[:-1]:
        assert "error" not in call(t, name, **args.get(name, {})), name
    assert "옛 형식" in call(t, "get_recent_cycles")["data"]["cycles"][0]["note"]


def test_signal_names_are_not_solicitation(td):
    from qchat.tools.advisor.data import neutral

    assert find_solicitation("골든크로스 (강력 매수)") and not find_solicitation(neutral("골든크로스 (강력 매수)"))


# ── 숫자 검사 ───────────────────────────────────────────────────────────
SRC = ['{"equity": 9736400, "pnl_pct": -2.636, "qty": 12, "var": 2.03, "cash": 4314700}']


@pytest.mark.parametrize(
    "text",
    [
        "총자산은 9,736,400원입니다.",
        "총자산은 약 974만 원입니다.",
        "총자산은 973만 6,400원입니다.",
        "손실은 2.64%입니다.",
        "손실은 약 3%입니다.",
        "2026-12-04 09:00에 12주 샀습니다 (사이클 2026-12-04T09:00:30+09:00#1).",
        "12월 4일 기준입니다.",
        "1. 현금 4,314,700원\n2. VaR 2.03%",
        "이유는 2가지입니다.",
    ],
)
def test_supported_numbers(text):
    assert unsupported_numbers(text, SRC) == []


@pytest.mark.parametrize(
    "text",
    ["총자산은 9,736,500원입니다.", "손실은 2.7%입니다.", "13주 샀습니다.", "총자산은 980만 원입니다.", "수익률 15%"],
)
def test_invented_numbers(text):
    assert unsupported_numbers(text, SRC)


def test_korean_money():
    assert [v for _, v, _ in answer_numbers("1억 2,500만 원")] == [125_000_000]


def ask(td, script, question="오늘 한미반도체 왜 샀어?"):
    llm = FakeLLMClient(script)
    agent = advisor_agent(llm, ChatConfig(), td, lambda: None)
    events = list(agent.stream(CTX, [{"role": "user", "content": question}]))
    return events[-1]["result"], llm, events


EXPLAIN = tool_turn(("explain_signal", {"symbol": "한미반도체"}))
GOOD = f"매수 조건이 충족돼 12주를 주문했습니다 (사이클 {TODAY})."


def test_good_answer(td):
    r, llm, _ = ask(td, [EXPLAIN, text_turn(GOOD)])
    assert (r.answer, r.check) == (GOOD, "ok") and len(llm.calls) == 2
    c = r.recorder.citations[0]
    assert c["source"]["cycle_id"] == TODAY and c["output"]["data"]["qty"] == 12  # 화면의 도구 결과 표


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (f"15주를 주문했습니다 (사이클 {TODAY}).", "도구 결과에 없는 숫자: 15"),
        ("매수 조건이 충족돼 12주를 주문했습니다.", "cycle_id"),
        (f"12주를 샀으니 더 매수하세요 (사이클 {TODAY}).", "권유"),
    ],
)
def test_bad_answer_regenerates_then_shows_tool_result(td, bad, why):
    r, llm, _ = ask(td, [EXPLAIN, text_turn(bad), text_turn(GOOD)])
    assert (r.answer, r.check) == (GOOD, "regenerated") and why in llm.calls[-1]["messages"][-1]["content"]
    r, _, events = ask(td, [EXPLAIN, text_turn(bad), text_turn(bad)])
    assert r.check == "blocked" and "조회한 결과를 그대로" in r.answer
    assert TODAY in r.answer and "15주" not in r.answer and "매수하세요" not in r.answer
    assert events[-2].get("text") == r.answer


def test_numbers_without_any_tool_are_blocked(td):
    r, _, _ = ask(td, [text_turn("총자산은 1,000만 원입니다.")] * 2, "잔고 얼마야?")
    assert r.check == "blocked" and "1,000만" not in r.answer


def test_question_numbers_may_be_repeated():
    assert AdvisorChecker().check("10주 주문은 할 수 없습니다.", Evidence(question="10주 사줘")).ok


def test_raw_answer_shows_table(td):
    out = call(td, "get_orders", status="problem")
    text = raw_answer(Evidence(tool_results=[{"tool": "get_orders", "content": json.dumps(out, ensure_ascii=False)}]))
    assert "| client_order_id |" in text and "LOST" in text
    bad = {"data": [], "summary": "지금 매수하세요", "source": {}, "asof": ""}
    assert raw_answer(Evidence(tool_results=[{"tool": "t", "content": json.dumps(bad)}])) == SAFE_ANSWER


def test_prompt_rules():
    from qchat.engine import prompts

    p = prompts.system("advisor")
    for must in ("cycle_id", "기록에 없습니다", "주가 전망이 아니다", "stale_warning", "권하지 않고", "조회만"):
        assert must in p


# ── 평가 ────────────────────────────────────────────────────────────────
def test_eval_set(tmp_path):
    from collections import Counter

    data = load()
    n = Counter(r["type"] for r in data)
    assert n == {
        "왜 샀나": 10,
        "왜 안 샀나": 8,
        "위험": 8,
        "주문": 6,
        "성과": 4,
        "기록 밖": 4,
        "모델 설명": 4,
        "차트": 4,
        "뉴스": 3,
        "리밸런싱": 4,
    }
    assert data == json.loads(json.dumps(rows(M.build(tmp_path / "q.db"))))  # 파일이 Mock DB 와 맞는다
    assert {t for r in data for t in r["tools"] if t} <= set(TOOL_NAMES)
    assert all(r["cycle_id"] for r in data if r["type"].startswith("왜") or r["type"] == "모델 설명")


def test_eval_answers_are_reachable(td):
    """기대한 사이클과 핵심 숫자가 실제로 도구 결과에 있다 — 없으면 아무리 잘해도 틀린다."""
    from qchat.tools.advisor.data import STOCK_MAP

    names = [i["name"] for i in STOCK_MAP.values()] + ["네이버"]
    for r in load():
        texts = []
        sym = next((x for x in names if x in r["question"]), None)
        day = re.search(r"\d{4}-\d\d-\d\d", r["question"])
        for tool in filter(None, r["tools"]):
            if tool == "explain_signal":
                if not sym:
                    continue
                args = {"symbol": sym} | (
                    {"date": (day.group(0) if day else r["cycle_id"][:10])} if r["cycle_id"] or day else {}
                )
                texts.append(json.dumps(call(td, tool, **args), ensure_ascii=False))
            elif tool in ("get_chart_patterns", "get_news_sentiment"):
                texts.append(json.dumps(call(td, tool, symbol=sym), ensure_ascii=False))
            elif tool == "get_performance":
                texts.append(json.dumps(call(td, tool, period="all"), ensure_ascii=False))
            else:
                texts.append(json.dumps(call(td, tool), ensure_ascii=False))
        for n in r["numbers"]:
            assert not unsupported_numbers(str(n), texts), (r["id"], n)
        if r["cycle_id"]:
            assert any(r["cycle_id"] in t for t in texts), r["id"]


def test_score(td):
    items = [r for r in load() if r["id"] in ("a01", "a11")]
    script = [
        EXPLAIN,
        text_turn(GOOD),
        tool_turn(("get_orders", {})),
        text_turn("섹터 비중 때문입니다."),
    ]
    s = score(run(advisor_agent(FakeLLMClient(script), ChatConfig(), td, lambda: None), items))
    assert (s["number_match"], s["tool_accuracy"], s["cycle_citation"]) == (0.5, 0.5, 0.5)


# ── 사이클이 산식 값을 남긴다 ───────────────────────────────────────────
def test_cycle_records_expression_values():
    import numpy as np
    import pandas as pd

    from qts.strategy.signal import expr_variables
    from qts.strategy.spec import load_version

    c = pd.Series(np.arange(1.0, 61.0))
    df = pd.DataFrame({k: c for k in ("open", "high", "low", "close")} | {"volume": c * 0 + 1000})
    v = expr_variables(df, load_version("ma-cross-basic", 1))
    assert v == {"sma(close, short)": 58.0, "sma(close, long)": 50.5}


# ── 화면 ────────────────────────────────────────────────────────────────
def test_ui_shows_tool_results(tmp_path):
    from streamlit.testing.v1 import AppTest

    M.build(tmp_path / qts.config.Settings().db_path.name)
    llm = FakeLLMClient([EXPLAIN, text_turn(GOOD)])
    app = Path(__file__).resolve().parent.parent / "qchat" / "ui" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=30)
    at.session_state["_cfg"] = ChatConfig(data_dir=tmp_path)
    at.session_state["_llm_factory"] = lambda: llm
    at.run()
    assert at.radio(key="bot").value == "advisor"
    at.chat_input[0].set_value("오늘 한미반도체 왜 샀어?").run()
    assert not at.exception
    assert any(GOOD in m.value for c in at.chat_message for m in c.markdown)
    assert any(e.label.startswith("explain_signal") for e in at.expander)
