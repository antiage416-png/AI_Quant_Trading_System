"""상품 수집: 금융감독원 금융상품통합비교공시 오픈API(예·적금), 사용자가 준 CSV(펀드)."""

from __future__ import annotations

import csv
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import qts.config as qts_config

from .store import ProductStore

KEY_ENV = "FINLIFE_API_KEY"
SERVICES = {"deposit": "depositProductsSearch", "saving": "savingProductsSearch"}
MAX_PAGES = 100
FUND_COLUMNS = ("code", "name", "company", "type", "risk_grade", "return_1y", "fee", "asof")

Fetch = Callable[[str, str, int], dict]  # (종류, 권역, 쪽) → API 응답


class CollectError(RuntimeError):
    """수집하지 못했다. 글은 사용자에게 그대로 보여 준다(키·주소를 담지 않는다)."""


def load_products_config() -> dict:
    return json.loads((qts_config.CONFIG_DIR / "products.json").read_text(encoding="utf-8"))


def api_fetch(cfg: dict) -> Fetch:
    if not cfg["storage_confirmed"]:
        raise CollectError(
            "금융감독원 오픈API 이용약관 제9조 3항은 정보의 복제·저장을 금지합니다. 저장해도 되는지 금융감독원에 확인한 뒤 "
            "config/products.json 의 storage_confirmed 를 true 로 바꾸세요."
        )
    qts_config.Settings.from_env()  # .env 읽기
    key = os.getenv(KEY_ENV, "").strip()
    if not key:
        raise CollectError(f".env 에 {KEY_ENV} 가 없습니다. finlife.fss.or.kr 에서 인증키를 받아 넣으세요.")

    def fetch(kind: str, group: str, page: int) -> dict:
        q = urllib.parse.urlencode({"auth": key, "topFinGrpNo": group, "pageNo": page})
        try:
            with urllib.request.urlopen(
                f"{cfg['base_url']}/{SERVICES[kind]}.json?{q}", timeout=cfg["timeout_sec"]
            ) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            raise CollectError(f"금융감독원 API 를 부르지 못했습니다({type(e).__name__})") from None  # 주소에 키가 있다

    return fetch


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _text(v) -> str:
    return " ".join(str(v or "").split())


def parse(body: dict) -> tuple[list[dict], list[dict], int]:
    """(상품, 금리, 전체 쪽 수)."""
    r = body.get("result") or {}
    code = str(r.get("err_cd", ""))
    if code != "000":
        raise CollectError(f"금융감독원 API 오류 {code}: {_text(r.get('err_msg'))}")
    products = [
        {
            "company_no": b["fin_co_no"],
            "code": b["fin_prdt_cd"],
            "company": _text(b["kor_co_nm"]),
            "name": _text(b["fin_prdt_nm"]),
            "join_way": _text(b.get("join_way")),
            "special": _text(b.get("spcl_cnd")),
            "member": _text(b.get("join_member")),
            "max_limit": None if _num(b.get("max_limit")) is None else int(_num(b["max_limit"])),
            "month": _text(b.get("dcls_month")),
        }
        for b in r.get("baseList") or []
    ]
    rates = [
        {
            "company_no": o["fin_co_no"],
            "code": o["fin_prdt_cd"],
            "rate_type": _text(o.get("intr_rate_type_nm")),
            "save_type": _text(o.get("rsrv_type_nm")),
            "months": int(o["save_trm"]),
            "rate": _num(o.get("intr_rate")),
            "rate_max": _num(o.get("intr_rate2")),
        }
        for o in r.get("optionList") or []
    ]
    return products, rates, int(r.get("max_page_no") or 1)


def collect_products(store: ProductStore, fetch: Fetch, groups, *, now: datetime | None = None) -> dict[str, int]:
    at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    out: dict[str, int] = {}
    for kind in SERVICES:
        for group in groups:
            products, rates, page, pages = [], [], 1, 1
            while page <= pages:
                p, r, pages = parse(fetch(kind, group, page))
                if pages > MAX_PAGES:
                    raise CollectError(f"쪽 수가 너무 많습니다: {pages}")
                products += p
                rates += r
                page += 1
            known = {(p["company_no"], p["code"]) for p in products}
            rates = [r for r in rates if (r["company_no"], r["code"]) in known]
            out[f"{kind}:{group}"] = store.replace_products(kind, group, products, rates, at)
    return out


def import_funds(store: ProductStore, path: Path, *, now: datetime | None = None) -> int:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    missing = [c for c in FUND_COLUMNS if not raw or c not in raw[0]]
    if missing:
        raise CollectError(f"CSV 에 필요한 열이 없습니다: {', '.join(missing)}")
    rows = []
    for n, r in enumerate(raw, 2):
        try:
            date.fromisoformat(r["asof"].strip())
            if not r["code"].strip() or not r["name"].strip():
                raise ValueError("code·name 이 비어 있음")
        except ValueError as e:
            raise CollectError(f"CSV {n}번째 줄: asof 는 YYYY-MM-DD, code·name 은 필수입니다 ({e})") from None
        grade = _num(r["risk_grade"])
        numbers = {
            "risk_grade": None if grade is None else int(grade),
            "return_1y": _num(r["return_1y"]),
            "fee": _num(r["fee"]),
        }
        rows.append({c: _text(r[c]) for c in FUND_COLUMNS} | numbers)
    return store.replace_funds(rows, (now or datetime.now(UTC)).isoformat(timespec="seconds"))
