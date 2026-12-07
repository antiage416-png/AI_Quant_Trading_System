"""M5 일일 리포트·알림 — run-day 가 만드는 reports/YYYY-MM-DD.md, 위험 지표 저장, 텔레그램(가짜 전송)."""

from __future__ import annotations

import logging
from dataclasses import replace

import pytest
from _live import CANDLES, SEMIS, Clock, FakeMarket, kst, live_cycle
from test_execution import _submit, env  # noqa: F401  (env 는 픽스처)

from qts.cli import main
from qts.config import Settings
from qts.engine.halt import emergency_halt
from qts.engine.run_day import RunDay
from qts.report import daily
from qts.report.notify import Notifier, build_notifier
from qts.report.telegram import TelegramChannel
from qts.store import queries

DAY = "2026-12-04"
TOKEN = "123456:SECRET-TOKEN"


class Post:
    def __init__(self, error: Exception | None = None):
        self.calls, self.error = [], error

    def __call__(self, url, body, timeout):
        if self.error:
            raise self.error
        self.calls.append((url, body))
        return 200


def _run_day(tmp_path, market=None):
    clock = Clock(kst(2026, 12, 4, 8, 50))
    cyc = live_cycle(tmp_path, clock, market=market, risk_daily_loss_limit_pct=0)
    post = Post()
    cyc.orders.notifier.channels.append(TelegramChannel(TOKEN, "42", post=post))
    result = RunDay(cyc, clock=clock, sleep=clock.sleep, reports_dir=tmp_path / "reports").run()
    return cyc, result, post


def test_run_day_writes_report_risk_and_summary(tmp_path):
    cyc, result, post = _run_day(tmp_path)
    path = tmp_path / "reports" / f"{DAY}.md"
    assert result["daily_report"] == str(path)
    text = path.read_text(encoding="utf-8")
    for word in ("자산·손익", "주문·체결", "슬리피지", "생략한 주문", "위험 지표", "VaR 95%", "HHI", "ML 상위 근거"):
        assert word in text
    risk = queries.risk_status(cyc.store)
    assert risk["var_cvar"]["date"] == DAY and risk["var_cvar"]["var_pct"] > 0
    assert set(risk["risk_contribution"]) == set(SEMIS) and sum(risk["risk_contribution"].values()) == pytest.approx(1, abs=1e-4)  # fmt: skip
    # 비중은 실제 보유 수량 × 종가 / 총자산
    held = {p["symbol"]: p["quantity"] for p in queries.account_status(cyc.store)["positions"]}
    equity = queries.account_status(cyc.store)["total_equity"]
    for s in SEMIS:
        assert risk["weights"][s] == pytest.approx(held[s] * CANDLES[s][-1]["close"] / equity, abs=1e-5)
    texts = [b["text"] for _u, b in post.calls]
    assert sum("fill:" in t for t in texts) == 3 and sum("daily_summary:" in t for t in texts) == 1
    assert queries.risk_status(cyc.store)["recent_alerts"] == []  # 체결·요약은 문제 알림이 아니다


def test_risk_failure_does_not_break_run_day(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "portfolio_risk", lambda *a, **k: 1 / 0)
    _cyc, result, _post = _run_day(tmp_path)
    assert result["status"] == "ok" and result["daily_report"]
    assert "계산하지 않음" in (tmp_path / "reports" / f"{DAY}.md").read_text(encoding="utf-8")


def test_partial_bar_of_today_is_not_used_for_risk(tmp_path):
    cyc, _r, _p = _run_day(tmp_path)
    market = FakeMarket()
    for s in SEMIS:
        bar = dict(market.candles[s][-1])
        bar.update(time=int(kst(2026, 12, 4, 9, 0).timestamp()), close=bar["close"] * 10)
        market.candles[s].append(bar)
    m = daily.update_snapshot_risk(cyc.store, market, DAY, cyc.settings, now=kst(2026, 12, 4, 11, 0))
    assert m["asof"] == "2026-12-03"
    m = daily.update_snapshot_risk(cyc.store, market, DAY, cyc.settings, now=kst(2026, 12, 4, 16, 0))
    assert m["asof"] == DAY


def test_report_contents_skips_ml_and_lost(tmp_path):
    cyc, _r, _p = _run_day(tmp_path)
    log = cyc.store.last_cycle()
    log["cycle_id"] = f"{DAY}T10:00:00+09:00#1"
    log["risk"]["skipped"] = [{"symbol": "005930.KS", "side": "buy", "reason": "sector_cap", "detail": "반도체 52%"}]
    log["candidates"][0]["ml"] = {
        "score": 1.0, "rank": 1, "of": 3, "model_id": "m", "shap_method": "linear",
        "shap_top": [["ret_20", 0.0012, "20일 수익률", 0.1, "20일 수익률 +10.00%(1개월 상승 추세) → 예측을 높임"]],
    }  # fmt: skip
    cyc.store.append_cycle(log)
    cyc.store.record_snapshot("2026-12-03", {"cash_balance": 0, "holdings_value": 0, "total_equity": 8_000_000})
    r = daily.build_report(cyc.store, DAY)
    text = daily.render(r)
    assert r["skipped_counts"] == {"sector_cap": 1} and "반도체 52%" in text
    assert "20일 수익률 +10.00%" in text and "ML 순위 1/3" in text
    assert r["prev_date"] == "2026-12-03" and r["day_change_pct"] == pytest.approx((r["equity"] / 8e6 - 1) * 100)
    assert len(r["orders"]) == r["fills"] == 3
    r["status_counts"]["LOST"] = 1
    assert "LOST 1건" in daily.summary_text(r)


def test_report_for_day_without_data(tmp_path):
    cyc, _r, _p = _run_day(tmp_path)
    assert "스냅샷이 없습니다" in daily.render(daily.build_report(cyc.store, "2026-11-02"))
    with pytest.raises(ValueError):
        daily.build_report(cyc.store, "../../etc")


def test_cli_report_paper(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("QUANT_CUSTOM_TREND_FILTER", "false")
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.setenv(k, "")
    base = ["--mode", "paper", "--broker", "mock", "--source", "mock"]
    main(["cycle", *base, "--signal-mode", "custom"])
    assert main(["report", *base, "--send"]) == 0
    out = capsys.readouterr().out
    assert "VaR" in out and "보내지 않았습니다" in out
    assert len(list((tmp_path / "reports").glob("20*.md"))) == 1
    assert main(["report", *base, "--date", "12/04"]) == 2


# ── 알림 ────────────────────────────────────────────────────────────────
def test_telegram_only_when_configured_and_only_four_kinds():
    assert build_notifier(Settings()).channels == []
    assert build_notifier(replace(Settings(), telegram_bot_token=TOKEN)).channels == []
    assert len(build_notifier(replace(Settings(), telegram_bot_token=TOKEN, telegram_chat_id="42")).channels) == 1
    post = Post()
    n = Notifier(channels=[TelegramChannel(TOKEN, "42", post=post)])
    for kind in ("fill", "daily_summary"):
        n.notice(kind, "x")
    for kind in ("halt", "order_lost", "order_rejected", "order_unknown"):
        n.alert(kind, "x")
    assert [b["text"].split()[1].rstrip(":") for _u, b in post.calls] == ["fill", "daily_summary", "halt", "order_lost"]
    assert all(b["chat_id"] == "42" for _u, b in post.calls)


def test_telegram_failure_is_swallowed_and_token_not_logged(caplog):
    post = Post(OSError(f"cannot open https://api.telegram.org/bot{TOKEN}/sendMessage"))
    n = Notifier(channels=[TelegramChannel(TOKEN, "42", post=post)])
    with caplog.at_level(logging.DEBUG):
        n.alert("halt", "정지")
    assert "텔레그램 전송 실패" in caplog.text and "SECRET" not in caplog.text


def test_telegram_masks_secrets_in_message():
    post = Post()
    TelegramChannel(TOKEN, "42", secrets=("5012345601",), post=post).send("계좌 5012345601")
    assert "5012345601" not in post.calls[0][1]["text"]
    assert Settings(telegram_bot_token=TOKEN).to_dict()["telegram_bot_token"] == "***"


def test_halt_and_fill_reach_channel(env):  # noqa: F811
    clock, store, _broker, mgr = env
    post = Post()
    mgr.notifier.channels.append(TelegramChannel(TOKEN, "42", post=post))
    _submit(mgr)
    clock.advance(minutes=2)
    mgr.confirm()
    mgr.confirm()  # 같은 체결을 두 번 알리지 않는다
    emergency_halt(store, mgr, "테스트")
    texts = [b["text"] for _u, b in post.calls]
    assert len(texts) == 2 and "체결 buy" in texts[0] and "비상정지" in texts[1]
