# 출처: lumina-invest local-py/lumina_local/broker.py @ 3459717
# 변경: import 경로 변경, broker 선택(--broker) 반영, 실전(KIS real) 주문 차단 가드 추가(M0).
#       M4: 전송 계층 분리(transport 주입 → 테스트는 네트워크 없이 KIS 응답 모의), 주문 결과 3분류
#       (접수 / OrderRejected / OrderUncertain), 일별주문체결조회·취소 추가, 잔고 응답 검증(보유 목록 누락 =
#       오류, 원본은 빈 계좌로 처리), 매도가능 수량, 호출 간격 제한, TR ID 를 config/kis.json 으로,
#       예외 메시지에서 계좌번호·키 가리기(원본은 URL 쿼리의 CANO 가 오류 메시지에 그대로 나간다).
"""브로커 클라이언트 — 한국투자증권(KIS) Open API 직접 호출 (PRD D7: 게이트웨이 없음).

  모의투자: https://openapivts.koreainvestment.com:29443  (KIS_PAPER=true)
  실전투자: https://openapi.koreainvestment.com:9443       (KIS_PAPER=false — build_broker 잠금 + qts/live)

접근토큰은 data/kis_token.json 에 캐시한다 — KIS 는 토큰 발급 호출 수를 제한하므로
프로세스를 다시 띄워도 유효기간(기본 24h) 안에는 재사용한다.
"""

from __future__ import annotations

import http.client
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import CONFIG_DIR
from ..data.market_data import HEADERS, http_json
from ..data.universe import code_of, name_of
from .base import BalanceError, BrokerError, OrderRejected, OrderUncertain, code6, scrub

logger = logging.getLogger(__name__)

REAL_URL = "https://openapi.koreainvestment.com:9443"
PAPER_URL = "https://openapivts.koreainvestment.com:29443"
KST = timezone(timedelta(hours=9))

_PERIOD_DAYS = {"1mo": 31, "3mo": 93, "6mo": 186, "1y": 400, "2y": 800, "5y": 1900, "10y": 3800}


class TransportError(Exception):
    """연결 실패·타임아웃 — 요청이 서버에 닿았는지 알 수 없다."""


def urllib_transport(method: str, url: str, *, params=None, headers=None, body=None, timeout: float = 15.0):
    """(HTTP 상태, JSON 본문 또는 None, 응답 헤더). 연결·타임아웃 오류만 TransportError."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={**HEADERS, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw, status, hdrs = resp.read(), resp.status, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw, status, hdrs = exc.read(), exc.code, dict(exc.headers or {})
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
        raise TransportError(f"{type(exc).__name__}: {exc}") from exc
    try:
        payload = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    return status, payload, hdrs


def load_kis_config(path: Path | None = None) -> dict:
    return json.loads((path or CONFIG_DIR / "kis.json").read_text(encoding="utf-8"))


class KISClient:
    """KIS Open API 동기 클라이언트(현재가 · 일봉 · 잔고 · 주문 · 당일 주문 목록 · 취소)."""

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        account_no: str,
        paper: bool = True,
        token_path: Path | None = None,
        timeout: float = 15.0,
        transport: Callable | None = None,
        config: dict | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        real_orders: bool = False,
    ):
        self.app_key = app_key
        self.app_secret = app_secret
        self.account_no = (account_no or "").replace("-", "")
        self.paper = paper
        self.real_orders = real_orders  # 실전 신규 주문 허용(build_broker 만 켠다)
        self.base_url = PAPER_URL if paper else REAL_URL
        self.timeout = timeout
        self.token_path = token_path
        self.transport = transport or urllib_transport
        self.config = config or load_kis_config()
        env = "paper" if paper else "real"
        self.tr = self.config["tr_ids"][env]
        self.min_interval = float(self.config.get("min_call_interval_sec", {}).get(env, 0.0) or 0.0)
        self.rate_limit_codes = set(self.config.get("rate_limit_codes") or [])
        self._sleep, self._clock = sleep, clock
        self._last_call = -1e18
        self._token: str | None = None
        self._token_exp: float = 0.0

    @property
    def environment(self) -> str:
        return "paper" if self.paper else "real"

    def _scrub(self, text: str) -> str:
        return scrub(text, self.account_no, self.app_key, self.app_secret, self._token or "")

    # ── 전송 ────────────────────────────────────────────────────────────
    def _throttle(self) -> None:
        wait = self._last_call + self.min_interval - self._clock()
        if wait > 0:
            self._sleep(wait)
        self._last_call = self._clock()

    def _call(self, method: str, path: str, *, tr_id: str | None = None, params=None, body=None, extra_headers=None):
        """(상태, 본문, 헤더). TransportError 는 그대로 올린다(호출자가 의미를 정한다)."""
        self._throttle()
        headers = self._headers(tr_id) if tr_id else {"content-type": "application/json; charset=utf-8"}
        headers.update(extra_headers or {})
        return self.transport(
            method, f"{self.base_url}{path}", params=params, headers=headers, body=body, timeout=self.timeout
        )

    # ── 토큰 ────────────────────────────────────────────────────────────
    def _load_cached_token(self) -> None:
        if not self.token_path or not self.token_path.exists():
            return
        try:
            data = json.loads(self.token_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if data.get("base_url") == self.base_url and float(data.get("expires_at", 0)) > time.time() + 60:
            self._token = data.get("access_token")
            self._token_exp = float(data["expires_at"])

    def _store_token(self, token: str, expires_in: int) -> None:
        self._token = token
        self._token_exp = time.time() + max(60, int(expires_in) - 300)  # 5분 여유
        if not self.token_path:
            return
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.token_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"access_token": token, "expires_at": self._token_exp, "base_url": self.base_url}),
            encoding="utf-8",
        )
        tmp.replace(self.token_path)
        try:
            self.token_path.chmod(0o600)
        except OSError:
            pass

    def token(self) -> str:
        if self._token and self._token_exp > time.time():
            return self._token
        self._load_cached_token()
        if self._token and self._token_exp > time.time():
            return self._token
        try:
            status, data, _ = self._call(
                "POST",
                "/oauth2/tokenP",
                body={"grant_type": "client_credentials", "appkey": self.app_key, "appsecret": self.app_secret},
            )
        except TransportError as exc:
            raise BrokerError(self._scrub(f"KIS 토큰 발급 실패: {exc}")) from exc
        if not data or not data.get("access_token"):
            raise BrokerError(self._scrub(f"KIS 토큰 응답 비정상 (HTTP {status}): {str(data)[:200]}"))
        self._store_token(data["access_token"], data.get("expires_in", 86_400))
        return self._token

    def _headers(self, tr_id: str) -> dict:
        return {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self.token()}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }

    @property
    def cano(self) -> str:
        return self.account_no[:8]

    @property
    def acnt_prdt_cd(self) -> str:
        return self.account_no[8:] or "01"

    # ── 시세(읽기 전용, MarketData 가 사용) ──────────────────────────────
    def quote(self, symbol: str) -> dict:
        data = http_json(
            f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price",
            {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code_of(symbol)},
            headers=self._headers(self.tr["quote"]),
            timeout=self.timeout,
        )
        out = data.get("output") or {}
        if not out.get("stck_prpr"):
            raise BrokerError(f"KIS 현재가 응답 비정상 {symbol}: {str(data)[:200]}")
        return {
            "symbol": symbol,
            "name": out.get("hts_kor_isnm") or name_of(symbol),
            "price": float(out["stck_prpr"]),
            "open": float(out.get("stck_oprc") or 0),
            "high": float(out.get("stck_hgpr") or 0),
            "low": float(out.get("stck_lwpr") or 0),
            "upper_limit": float(out.get("stck_mxpr") or 0) or None,
            "lower_limit": float(out.get("stck_llam") or 0) or None,
            "volume": int(out.get("acml_vol") or 0),
            "change_pct": float(out.get("prdy_ctrt") or 0),
            "source": "kis",
        }

    def daily_candles(self, symbol: str, period: str = "2y") -> dict:
        """일봉. KIS 는 한 번에 최대 100영업일을 주므로 기간만큼 나눠 받아 과거→현재 순으로 합친다."""
        days = _PERIOD_DAYS.get(period, 400)
        end = datetime.now(KST).date()
        start_limit = end - timedelta(days=days)
        rows: dict[str, dict] = {}
        cursor = end
        for _ in range(20):  # 100영업일 × 20 ≈ 8년
            if cursor < start_limit:
                break
            window_start = max(start_limit, cursor - timedelta(days=140))
            data = http_json(
                f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
                {
                    "FID_COND_MRKT_DIV_CODE": "J",
                    "FID_INPUT_ISCD": code_of(symbol),
                    "FID_INPUT_DATE_1": window_start.strftime("%Y%m%d"),
                    "FID_INPUT_DATE_2": cursor.strftime("%Y%m%d"),
                    "FID_PERIOD_DIV_CODE": "D",
                    "FID_ORG_ADJ_PRC": "0",
                },
                headers=self._headers(self.tr["daily"]),
                timeout=self.timeout,
            )
            chunk = [r for r in (data.get("output2") or []) if r.get("stck_bsop_date") and r.get("stck_clpr")]
            if not chunk:
                break
            for r in chunk:
                date_str = r["stck_bsop_date"]
                ts = int(datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=KST).timestamp())
                rows[date_str] = {
                    "time": ts,
                    "open": float(r.get("stck_oprc") or 0),
                    "high": float(r.get("stck_hgpr") or 0),
                    "low": float(r.get("stck_lwpr") or 0),
                    "close": float(r["stck_clpr"]),
                    "volume": int(float(r.get("acml_vol") or 0)),
                }
            oldest = min(chunk, key=lambda r: r["stck_bsop_date"])["stck_bsop_date"]
            cursor = datetime.strptime(oldest, "%Y%m%d").date() - timedelta(days=1)
        candles = [rows[k] for k in sorted(rows)]
        return {"symbol": symbol, "interval": "1d", "period": period, "candles": candles, "source": "kis"}

    # ── 잔고 ────────────────────────────────────────────────────────────
    def balance(self) -> dict:
        """정규화 잔고. 응답 이상은 BalanceError(빈 계좌로 간주하지 않음, F-O7)."""
        try:
            status, data, _ = self._call(
                "GET",
                "/uapi/domestic-stock/v1/trading/inquire-balance",
                tr_id=self.tr["balance"],
                params={
                    "CANO": self.cano,
                    "ACNT_PRDT_CD": self.acnt_prdt_cd,
                    "AFHR_FLPR_YN": "N",
                    "OFL_YN": "",
                    "INQR_DVSN": "02",
                    "UNPR_DVSN": "01",
                    "FUND_STTL_ICLD_YN": "N",
                    "FNCG_AMT_AUTO_RDPT_YN": "N",
                    "PRCS_DVSN": "01",
                    "CTX_AREA_FK100": "",
                    "CTX_AREA_NK100": "",
                },
            )
        except TransportError as exc:
            raise BalanceError(self._scrub(f"KIS 잔고 조회 실패: {exc}")) from exc
        if not isinstance(data, dict):
            raise BalanceError(f"KIS 잔고 응답 본문 없음 (HTTP {status})")
        if str(data.get("rt_cd", "0")) != "0":
            raise BalanceError(self._scrub(f"KIS 잔고 조회 거부 [{data.get('msg_cd')}] {data.get('msg1')}"))
        if not isinstance(data.get("output1"), list):
            raise BalanceError("KIS 잔고 응답에 보유종목(output1) 목록이 없음")
        out2 = data.get("output2")
        if not isinstance(out2, list) or not out2 or not isinstance(out2[0], dict):
            raise BalanceError("KIS 잔고 응답에 계좌 요약(output2)이 없음")
        summary = out2[0]
        holdings = []
        for h in data["output1"]:
            qty = int(float(h.get("hldg_qty") or 0))
            if qty == 0:
                continue
            holdings.append(
                {
                    "symbol": code6(h.get("pdno", "")),
                    "name": h.get("prdt_name", ""),
                    "quantity": qty,
                    "sellable_qty": int(float(h.get("ord_psbl_qty") if h.get("ord_psbl_qty") is not None else qty)),
                    "avg_price": float(h.get("pchs_avg_pric") or 0),
                    "current_price": float(h.get("prpr") or 0),
                    "eval_amount": float(h.get("evlu_amt") or 0),
                    "gain_loss": float(h.get("evlu_pfls_amt") or 0),
                    "gain_pct": float(h.get("evlu_pfls_rt") or 0),
                }
            )
        # 매수 여력은 D+2 정산 예수금(prvs_rcdl_excc_amt) 기준 — 당일 매수 대금이 빠진 값. 없으면 예수금 총액.
        cash_raw = summary.get("prvs_rcdl_excc_amt")
        if cash_raw in (None, ""):
            cash_raw = summary.get("dnca_tot_amt")
        return {
            "total_eval": float(summary.get("tot_evlu_amt") or 0),
            "total_buy": float(summary.get("pchs_amt_smtl_amt") or 0),
            "total_gain": float(summary.get("evlu_pfls_smtl_amt") or 0),
            "cash": float(cash_raw or 0),
            "deposit": float(summary.get("dnca_tot_amt") or 0),
            "holdings": holdings,
            "environment": self.environment,
        }

    # ── 주문 ────────────────────────────────────────────────────────────
    def place_order(self, symbol: str, side: str, quantity: int, price: float, order_type: str = "LIMIT") -> dict:
        """현금 매수/매도. 접수 → dict, 거부 → OrderRejected, 결과 모름 → OrderUncertain.

        주문 POST 는 재시도하지 않는다. 단 호출 한도 초과(EGW00201)는 KIS 가 처리하지 않은 것이 확실하므로 1회만 다시 보낸다.
        """
        if side not in ("buy", "sell"):
            raise BrokerError(f"알 수 없는 주문 방향: {side}")
        if not self.paper and not self.real_orders:
            raise OrderRejected("실전 주문이 허용되지 않은 클라이언트", code="REAL_BLOCKED")
        market = str(order_type).upper() == "MARKET"
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "PDNO": code_of(symbol),
            "ORD_DVSN": "01" if market else "00",
            "ORD_QTY": str(int(quantity)),
            "ORD_UNPR": "0" if market else str(int(price)),
        }
        for attempt in (1, 2):
            try:
                status, data, _ = self._call(
                    "POST", "/uapi/domestic-stock/v1/trading/order-cash", tr_id=self.tr[side], body=body
                )
            except TransportError as exc:
                raise OrderUncertain(self._scrub(f"KIS 주문 전송 결과 미확인: {exc}")) from exc
            except BrokerError as exc:  # 토큰 발급 실패 — 주문은 나가지 않았다
                raise OrderRejected(str(exc), code="TOKEN") from exc
            if isinstance(data, dict) and "rt_cd" in data:
                if str(data.get("rt_cd")) == "0":
                    break
                code = str(data.get("msg_cd") or "")
                if attempt == 1 and code in self.rate_limit_codes:
                    self._sleep(1.0)
                    continue
                raise OrderRejected(
                    self._scrub(f"KIS 주문 거부 [{code}] {data.get('msg1', '')}"), code=code, rt_cd=str(data["rt_cd"])
                )
            if status >= 500 or status == 0:
                raise OrderUncertain(f"KIS 주문 응답 본문 없음 (HTTP {status}) — 접수 여부 미확인")
            raise OrderRejected(f"KIS 주문 HTTP {status} (본문 없음)", code=f"HTTP{status}")
        out = data.get("output") or {}
        order_no = out.get("ODNO") or out.get("ORNO")
        if not order_no:
            raise OrderUncertain("KIS 주문 응답 rt_cd=0 인데 주문번호(ODNO) 없음")
        return {
            "status": "submitted",
            "broker": "kis",
            "environment": self.environment,
            "order_no": str(order_no),
            "org_no": str(out.get("KRX_FWDG_ORD_ORGNO") or ""),
            "order_time": str(out.get("ORD_TMD") or ""),
            "order_type": "MARKET" if market else "LIMIT",
            "message": data.get("msg1", ""),
        }

    def today_orders(self, day: str | None = None) -> list[dict]:
        """당일(또는 day=YYYYMMDD) 주문·체결 목록(일별주문체결조회). 연속조회는 config max_pages 까지.

        KIS 모의투자는 이 목록(output1)을 비워 돌려주는 경우가 있다(lumina 계약서 v0.4) → 체결 추정(F-O6)이 대신한다.
        """
        d = day or datetime.now(KST).strftime("%Y%m%d")
        rows: list[dict] = []
        fk, nk, cont = "", "", ""
        for _ in range(int(self.config.get("max_pages", 10))):
            try:
                status, data, hdrs = self._call(
                    "GET",
                    "/uapi/domestic-stock/v1/trading/inquire-daily-ccld",
                    tr_id=self.tr["daily_ccld"],
                    params={
                        "CANO": self.cano,
                        "ACNT_PRDT_CD": self.acnt_prdt_cd,
                        "INQR_STRT_DT": d,
                        "INQR_END_DT": d,
                        "SLL_BUY_DVSN_CD": "00",
                        "INQR_DVSN": "00",
                        "PDNO": "",
                        "CCLD_DVSN": "00",
                        "ORD_GNO_BRNO": "",
                        "ODNO": "",
                        "INQR_DVSN_3": "00",
                        "INQR_DVSN_1": "",
                        "CTX_AREA_FK100": fk,
                        "CTX_AREA_NK100": nk,
                    },
                    extra_headers={"tr_cont": cont} if cont else None,
                )
            except TransportError as exc:
                raise BrokerError(self._scrub(f"KIS 주문 목록 조회 실패: {exc}")) from exc
            if not isinstance(data, dict) or str(data.get("rt_cd", "")) != "0":
                msg = (data or {}).get("msg1") if isinstance(data, dict) else None
                raise BrokerError(self._scrub(f"KIS 주문 목록 조회 거부 (HTTP {status}) {msg or ''}"))
            for r in data.get("output1") or []:
                rows.append(parse_ccld_row(r))
            more = str((hdrs or {}).get("tr_cont") or "") in ("F", "M")
            fk, nk = str(data.get("ctx_area_fk100") or ""), str(data.get("ctx_area_nk100") or "")
            if not more or not nk.strip():
                break
            cont = "N"
        return rows

    def cancel_order(self, order_no: str, org_no: str | None = None, qty: int = 0) -> dict:
        """전량 취소 요청(정정취소, RVSE_CNCL_DVSN_CD=02). 거부·결과 모름 모두 BrokerError 계열."""
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "KRX_FWDG_ORD_ORGNO": org_no or "",
            "ORGN_ODNO": str(order_no),
            "ORD_DVSN": "00",
            "RVSE_CNCL_DVSN_CD": "02",
            "ORD_QTY": "0",
            "ORD_UNPR": "0",
            "QTY_ALL_ORD_YN": "Y",
        }
        try:
            status, data, _ = self._call(
                "POST", "/uapi/domestic-stock/v1/trading/order-rvsecncl", tr_id=self.tr["cancel"], body=body
            )
        except TransportError as exc:
            raise OrderUncertain(self._scrub(f"KIS 취소 전송 결과 미확인: {exc}")) from exc
        if not isinstance(data, dict) or "rt_cd" not in data:
            raise OrderUncertain(f"KIS 취소 응답 본문 없음 (HTTP {status})")
        if str(data["rt_cd"]) != "0":
            raise OrderRejected(
                self._scrub(f"KIS 취소 거부 [{data.get('msg_cd')}] {data.get('msg1', '')}"),
                code=str(data.get("msg_cd") or ""),
                rt_cd=str(data["rt_cd"]),
            )
        out = data.get("output") or {}
        return {"order_no": str(out.get("ODNO") or ""), "message": data.get("msg1", "")}


def parse_ccld_row(r: dict) -> dict:
    """일별주문체결조회 output1 한 행 → 정규화. 취소 행(원주문번호 orgn_odno 가 있는 취소 주문)도 그대로 준다."""
    qty = int(float(r.get("ord_qty") or 0))
    filled = int(float(r.get("tot_ccld_qty") or 0))
    cancel_qty = int(float(r.get("cncl_cfrm_qty") or 0))
    reject_qty = int(float(r.get("rjct_qty") or 0))
    remaining = int(float(r.get("rmn_qty") if r.get("rmn_qty") not in (None, "") else max(0, qty - filled)))
    return {
        "order_no": str(r.get("odno") or ""),
        "orig_order_no": str(r.get("orgn_odno") or ""),
        "org_no": str(r.get("ord_gno_brno") or ""),
        "symbol": code6(r.get("pdno", "")),
        "side": "sell" if str(r.get("sll_buy_dvsn_cd")) == "01" else "buy",
        "qty": qty,
        "price": float(r.get("ord_unpr") or 0),
        "filled_qty": filled,
        "avg_price": float(r.get("avg_prvs") or 0),
        "remaining_qty": remaining,
        "cancelled": str(r.get("cncl_yn") or "").upper() == "Y" or cancel_qty > 0,
        "rejected": reject_qty > 0,
        "order_time": str(r.get("ord_tmd") or ""),
    }


def same_order_no(a: str | None, b: str | None) -> bool:
    """KIS 주문번호는 응답마다 앞자리 0 채움이 다를 수 있다('0000117057' vs '117057')."""
    if not a or not b:
        return False
    return str(a).lstrip("0") == str(b).lstrip("0")


def build_market_client(settings) -> KISClient | None:
    """시세 소스가 kis 일 때 쓸 조회용 클라이언트(주문 권한과 무관)."""
    if settings.market_data_source != "kis" or not (settings.kis_app_key and settings.kis_app_secret):
        return None
    return KISClient(
        settings.kis_app_key,
        settings.kis_app_secret,
        settings.kis_account_no,
        paper=settings.kis_paper,
        token_path=settings.data_dir / "kis_token.json",
        timeout=settings.http_timeout,
    )


__all__ = ["KISClient", "TransportError", "build_market_client", "parse_ccld_row", "same_order_no", "urllib_transport"]
