"""KIS 클라이언트 — 네트워크 없이 전송 계층(transport)을 모의해 응답 분류·정규화·검증·마스킹을 확인한다."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qts.broker import build_broker, validate_balance
from qts.broker.base import BalanceError, BrokerError, OrderRejected, OrderUncertain, scrub
from qts.broker.kis import KISClient, TransportError, parse_ccld_row, same_order_no
from qts.broker.real_guard import (
    REAL_TRADING_UNLOCKED,
    RealTradingBlocked,
    check_real_order,
    confirm_real_switch,
)
from qts.broker.settings import OrderConfig
from qts.config import Settings

FIX = Path(__file__).parent / "fixtures" / "kis"
ACCOUNT = "5012345601"


def fx(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class FakeTransport:
    """경로별 응답 큐. 응답은 (status, body, headers) 또는 예외."""

    def __init__(self, routes: dict[str, list]):
        self.routes = {k: list(v) for k, v in routes.items()}
        self.calls: list[dict] = []

    def __call__(self, method, url, *, params=None, headers=None, body=None, timeout=15.0):
        path = url.split(":29443")[-1].split(":9443")[-1]
        self.calls.append({"method": method, "path": path, "params": params, "headers": headers, "body": body})
        if path == "/oauth2/tokenP":
            return 200, {"access_token": "tok-abcdef123456", "expires_in": 86400}, {}
        queue = self.routes.get(path)
        if not queue:
            raise AssertionError(f"예상하지 않은 호출 {method} {path}")
        resp = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(resp, Exception):
            raise resp
        return resp


ORDER = "/uapi/domestic-stock/v1/trading/order-cash"
BAL = "/uapi/domestic-stock/v1/trading/inquire-balance"
CCLD = "/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
CANCEL = "/uapi/domestic-stock/v1/trading/order-rvsecncl"


def client(routes, **kw) -> tuple[KISClient, FakeTransport]:
    t = FakeTransport(routes)
    sleeps: list[float] = []
    c = KISClient("app-key-xyz", "app-secret-xyz", ACCOUNT, paper=True, transport=t, sleep=sleeps.append, **kw)
    c.sleeps = sleeps
    return c, t


# ── 주문 결과 3분류 ───────────────────────────────────────────────────────
def test_order_accepted_returns_order_no_and_paper_tr_id():
    c, t = client({ORDER: [(200, fx("order_ok.json"), {})]})
    r = c.place_order("005930.KS", "buy", 10, 71_100)
    assert r["order_no"] == "0000117057" and r["org_no"] == "00950" and r["order_time"] == "090012"
    call = t.calls[-1]
    assert call["headers"]["tr_id"] == "VTTC0802U"
    assert call["body"]["PDNO"] == "005930" and call["body"]["ORD_UNPR"] == "71100" and call["body"]["ORD_DVSN"] == "00"


def test_sell_uses_sell_tr_id():
    c, t = client({ORDER: [(200, fx("order_ok.json"), {})]})
    c.place_order("000660.KS", "sell", 1, 180_000)
    assert t.calls[-1]["headers"]["tr_id"] == "VTTC0801U"


def test_order_rejected_rt_cd_nonzero():
    c, _ = client({ORDER: [(200, fx("order_reject.json"), {})]})
    with pytest.raises(OrderRejected) as e:
        c.place_order("005930.KS", "buy", 10, 71_100)
    assert e.value.code == "APBK0952" and e.value.rt_cd == "1"


def test_order_rejected_even_with_http_500_when_body_has_rt_cd():
    c, _ = client({ORDER: [(500, fx("order_reject.json"), {})]})
    with pytest.raises(OrderRejected):
        c.place_order("005930.KS", "buy", 10, 71_100)


def test_order_timeout_is_uncertain():
    c, _ = client({ORDER: [TransportError("timed out")]})
    with pytest.raises(OrderUncertain):
        c.place_order("005930.KS", "buy", 10, 71_100)


def test_order_5xx_without_body_is_uncertain_4xx_is_rejected():
    c, _ = client({ORDER: [(502, None, {})]})
    with pytest.raises(OrderUncertain):
        c.place_order("005930.KS", "buy", 10, 71_100)
    c, _ = client({ORDER: [(403, None, {})]})
    with pytest.raises(OrderRejected):
        c.place_order("005930.KS", "buy", 10, 71_100)


def test_order_ok_without_order_no_is_uncertain():
    c, _ = client({ORDER: [(200, {"rt_cd": "0", "msg1": "ok", "output": {}}, {})]})
    with pytest.raises(OrderUncertain):
        c.place_order("005930.KS", "buy", 10, 71_100)


def test_rate_limited_order_is_retried_once_then_rejected():
    c, t = client({ORDER: [(200, fx("order_rate_limited.json"), {}), (200, fx("order_ok.json"), {})]})
    assert c.place_order("005930.KS", "buy", 1, 71_100)["order_no"] == "0000117057"
    assert sum(1 for x in t.calls if x["path"] == ORDER) == 2
    c, t = client({ORDER: [(200, fx("order_rate_limited.json"), {})]})
    with pytest.raises(OrderRejected) as e:
        c.place_order("005930.KS", "buy", 1, 71_100)
    assert e.value.code == "EGW00201" and sum(1 for x in t.calls if x["path"] == ORDER) == 2


# ── 잔고 ────────────────────────────────────────────────────────────────
def test_balance_normalized_and_validated():
    c, t = client({BAL: [(200, fx("balance_ok.json"), {})]})
    b = c.balance()
    assert t.calls[-1]["headers"]["tr_id"] == "VTTC8434R"
    assert b["cash"] == 9_285_000  # D+2 정산 예수금
    assert b["total_eval"] == 10_006_000
    assert [h["symbol"] for h in b["holdings"]] == ["005930"]  # 수량 0 은 뺀다
    holdings = validate_balance(b)
    assert holdings["005930"]["quantity"] == 10 and holdings["005930"]["sellable_qty"] == 10


def test_balance_missing_holdings_is_error_not_empty_account():
    c, _ = client({BAL: [(200, fx("balance_missing_output1.json"), {})]})
    with pytest.raises(BalanceError, match="output1"):
        c.balance()


def test_balance_transport_error_and_reject_are_errors():
    c, _ = client({BAL: [TransportError("reset")]})
    with pytest.raises(BalanceError):
        c.balance()
    c, _ = client({BAL: [(200, {"rt_cd": "1", "msg_cd": "X", "msg1": "실패"}, {})]})
    with pytest.raises(BalanceError):
        c.balance()


@pytest.mark.parametrize(
    "bad",
    [
        {"cash": 1, "total_eval": 0, "holdings": []},  # 평가액 0
        {"cash": 1, "total_eval": -5, "holdings": []},
        {"cash": -1, "total_eval": 10, "holdings": []},
        {"cash": 1, "total_eval": 10},  # 보유 목록 없음
        {"cash": 1, "total_eval": 10, "holdings": [{"symbol": "005930", "quantity": -1}]},  # 음수 수량
        {"cash": 1, "total_eval": 10, "holdings": [{"symbol": "005930", "quantity": 1, "sellable_qty": 2}]},
        {"cash": 1, "total_eval": float("nan"), "holdings": []},
        {"cash": 1, "total_eval": 10, "holdings": [{"symbol": "ABC", "quantity": 1}]},
    ],
)
def test_validate_balance_rejects_bad_payloads(bad):
    with pytest.raises(BalanceError):
        validate_balance(bad)


# ── 당일 주문 목록·취소 ─────────────────────────────────────────────────
def test_today_orders_parses_fills_and_cancel_rows():
    c, t = client({CCLD: [(200, fx("ccld_rows.json"), {"tr_cont": "D"})]})
    rows = c.today_orders("20261204")
    assert t.calls[-1]["headers"]["tr_id"] == "VTTC8001R"
    assert t.calls[-1]["params"]["INQR_STRT_DT"] == "20261204"
    buy, sell, cancel = rows
    assert buy == parse_ccld_row(fx("ccld_rows.json")["output1"][0])
    assert (buy["side"], buy["filled_qty"], buy["remaining_qty"], buy["avg_price"]) == ("buy", 10, 0, 71_000)
    assert (sell["side"], sell["filled_qty"], sell["remaining_qty"]) == ("sell", 2, 3)
    assert cancel["orig_order_no"] == "0000117058" and cancel["cancelled"] is True
    assert same_order_no("117057", buy["order_no"])


def test_today_orders_paper_empty_list():
    c, _ = client({CCLD: [(200, fx("ccld_empty_paper.json"), {})]})
    assert c.today_orders() == []


def test_today_orders_follows_continuation_pages():
    page1 = fx("ccld_rows.json") | {"ctx_area_nk100": "NEXT"}
    page2 = fx("ccld_empty_paper.json") | {"output1": [fx("ccld_rows.json")["output1"][0]]}
    c, t = client({CCLD: [(200, page1, {"tr_cont": "M"}), (200, page2, {"tr_cont": "D"})]})
    assert len(c.today_orders("20261204")) == 4
    assert t.calls[-1]["params"]["CTX_AREA_NK100"] == "NEXT" and t.calls[-1]["headers"]["tr_cont"] == "N"


def test_cancel_order_body_and_errors():
    c, t = client({CANCEL: [(200, fx("cancel_ok.json"), {})]})
    c.cancel_order("0000117058", "00950", 3)
    call = t.calls[-1]
    assert call["headers"]["tr_id"] == "VTTC0803U"
    assert call["body"]["ORGN_ODNO"] == "0000117058" and call["body"]["RVSE_CNCL_DVSN_CD"] == "02"
    assert call["body"]["QTY_ALL_ORD_YN"] == "Y" and call["body"]["KRX_FWDG_ORD_ORGNO"] == "00950"
    c, _ = client({CANCEL: [(200, {"rt_cd": "1", "msg_cd": "APBK0918", "msg1": "취소 가능 수량 없음"}, {})]})
    with pytest.raises(OrderRejected):
        c.cancel_order("1", "00950")
    c, _ = client({CANCEL: [TransportError("timeout")]})
    with pytest.raises(OrderUncertain):
        c.cancel_order("1", "00950")


# ── 호출 간격·마스킹 ───────────────────────────────────────────────────
def test_calls_are_throttled_to_min_interval():
    clock = iter([0.0, 0.0, 0.1, 0.55, 0.6, 1.15, 1.2, 1.75])
    c, _ = client({BAL: [(200, fx("balance_ok.json"), {})]}, clock=lambda: next(clock))
    c.balance()  # 토큰 + 잔고
    c.balance()
    assert c.min_interval == pytest.approx(0.55)
    assert c.sleeps and all(s > 0 for s in c.sleeps)


def test_errors_never_contain_account_or_keys():
    c, _ = client({BAL: [TransportError(f"failed GET ...?CANO={ACCOUNT[:8]}&appkey=app-key-xyz")]})
    with pytest.raises(BalanceError) as e:
        c.balance()
    msg = str(e.value)
    assert ACCOUNT[:8] not in msg and "app-key-xyz" not in msg and "CANO=***" in msg
    assert "tok-abc" not in scrub("Bearer tok-abcdef123456", "tok-abcdef123456")


def test_token_cached_to_file_with_0600(tmp_path):
    c, t = client({BAL: [(200, fx("balance_ok.json"), {})]}, token_path=tmp_path / "kis_token.json")
    c.balance()
    assert (tmp_path / "kis_token.json").stat().st_mode & 0o777 == 0o600
    c2 = KISClient("app-key-xyz", "app-secret-xyz", ACCOUNT, transport=t, token_path=tmp_path / "kis_token.json")
    c2.balance()
    assert sum(1 for x in t.calls if x["path"] == "/oauth2/tokenP") == 1


# ── 실전 안전장치(F-O9): 코드·테스트만 ───────────────────────────────────
def test_real_trading_build_lock_is_closed_in_m4():
    assert REAL_TRADING_UNLOCKED is False
    s = Settings(
        mode="live", kis_paper=False, kis_real_enabled=True, kis_app_key="k", kis_app_secret="s", kis_account_no=ACCOUNT
    )
    phrase = OrderConfig.load().real_confirm_phrase
    with pytest.raises(RealTradingBlocked, match="차단"):
        build_broker(s, real_confirm_phrase=phrase)  # 설정 + 확인 문구가 다 맞아도 M4 에서는 막힌다
    with pytest.raises(BrokerError):
        build_broker(
            Settings(mode="live", kis_paper=False, kis_app_key="k", kis_app_secret="s", kis_account_no=ACCOUNT)
        )


def test_real_switch_requires_both_setting_and_phrase():
    cfg = OrderConfig.load()
    on = Settings(kis_real_enabled=True)
    off = Settings(kis_real_enabled=False)
    assert confirm_real_switch(on, cfg.real_confirm_phrase, cfg) is True
    assert confirm_real_switch(on, "네", cfg) is False
    assert confirm_real_switch(off, cfg.real_confirm_phrase, cfg) is False


def test_real_amount_limits():
    cfg = OrderConfig.load()
    assert cfg.real_max_order_krw == 500_000 and cfg.real_max_daily_krw == 2_000_000
    assert check_real_order(500_000, 0, cfg) is None
    assert "1회" in check_real_order(500_001, 0, cfg)
    assert "일 주문 총액" in check_real_order(400_000, 1_700_000, cfg)
    assert check_real_order(0, 0, cfg)


def test_paper_broker_built_only_with_keys(tmp_path):
    s = Settings(data_dir=tmp_path, mode="live", broker="kis")
    with pytest.raises(BrokerError, match="키"):
        build_broker(s)
    k = build_broker(
        Settings(data_dir=tmp_path, mode="live", kis_app_key="k", kis_app_secret="s", kis_account_no=ACCOUNT)
    )
    assert isinstance(k, KISClient) and k.paper and k.environment == "paper"
