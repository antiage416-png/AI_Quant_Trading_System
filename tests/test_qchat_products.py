"""B5-B: 예금·적금·펀드 수집과 조회 도구."""

from __future__ import annotations

import copy
import io
import json
import urllib.error

import pytest
from rag_fakes import make_searcher

from qchat.app import finance_doc_agent
from qchat.cli import main as cli
from qchat.config import ChatConfig
from qchat.engine.context import ServerContext
from qchat.engine.route import choose_path
from qchat.engine.tools import execute
from qchat.eval import products as P
from qchat.llm.base import ToolCall
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.products import collect as C
from qchat.products.store import ProductStore
from qchat.tools.finance import build_registry

CTX = ServerContext.for_bot("u", "s", "finance")
RAW = json.loads(P.FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def db(tmp_path):
    P.build(tmp_path / "products.db")
    return tmp_path / "products.db"


def call(db, name, **args):
    return execute(build_registry(lambda: None, db), CTX, ToolCall("1", name, args))


def counts(db):
    s = ProductStore(db, readonly=True)
    out = [s.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("products", "rates", "funds")]
    s.close()
    return out


# ── 수집 ────────────────────────────────────────────────────────────────
def test_collect_twice_has_no_duplicates(db):
    first = counts(db)
    P.build(db)
    assert counts(db) == first == [4, 7, 3]


def test_removed_product_disappears_and_failure_keeps_old(db):
    raw = copy.deepcopy(RAW)
    r = raw["deposit:020000"]["result"]
    r["baseList"].pop()
    s = ProductStore(db)
    C.collect_products(s, lambda k, g, p: raw[f"{k}:{g}"], P.GROUPS)
    assert counts(db)[:2] == [3, 5]  # 없어진 상품의 금리도 함께 사라진다
    bad = {"result": {"err_cd": "010", "err_msg": "미등록 인증키"}}
    with pytest.raises(C.CollectError, match="미등록"):
        C.collect_products(s, lambda k, g, p: bad, P.GROUPS)
    assert counts(db)[:2] == [3, 5]
    s.close()


def test_all_pages_are_read(tmp_path):
    def fetch(kind, group, page):
        base = {"fin_co_no": "A", "fin_prdt_cd": f"{kind}{page}", "kor_co_nm": "은행", "fin_prdt_nm": f"상품{page}"}
        return {"result": {"err_cd": "000", "max_page_no": "3", "baseList": [base], "optionList": []}}

    s = ProductStore(tmp_path / "p.db")
    assert C.collect_products(s, fetch, ["020000"]) == {"deposit:020000": 3, "saving:020000": 3}
    s.close()


def test_storage_is_locked_until_terms_are_confirmed(monkeypatch, capsys):
    monkeypatch.setenv(C.KEY_ENV, "k" * 32)
    assert C.load_products_config()["storage_confirmed"] is False
    assert cli(["collect", "bank"]) == 1 and "복제·저장을 금지" in capsys.readouterr().err


def test_key_never_appears_in_errors(monkeypatch):
    key = "abcdef0123456789" * 2
    monkeypatch.setenv(C.KEY_ENV, key)

    def boom(url, timeout):
        assert key in url and url.startswith("https://")
        raise urllib.error.HTTPError(url, 500, "x", {}, io.BytesIO())

    monkeypatch.setattr(C.urllib.request, "urlopen", boom)
    with pytest.raises(C.CollectError) as e:
        C.api_fetch(C.load_products_config() | {"storage_confirmed": True})("deposit", "020000", 1)
    assert key not in str(e.value) and e.value.__suppress_context__


def test_missing_key(monkeypatch):
    monkeypatch.setenv(C.KEY_ENV, "")
    with pytest.raises(C.CollectError, match=C.KEY_ENV):
        C.api_fetch({"storage_confirmed": True})


@pytest.mark.parametrize("text", ["code,name\n1,a", "", ",".join(C.FUND_COLUMNS) + "\nF,이름,회사,주식형,1,1,1,작년"])
def test_bad_fund_csv_changes_nothing(db, tmp_path, text):
    (tmp_path / "f.csv").write_text(text, encoding="utf-8")
    s = ProductStore(db)
    with pytest.raises(C.CollectError):
        C.import_funds(s, tmp_path / "f.csv")
    assert counts(db)[2] == 3
    s.close()


# ── 도구 ────────────────────────────────────────────────────────────────
def test_bank_search(db):
    r = call(db, "search_bank_products", kind="deposit", months=12)
    assert [(x["company"], x["base_rate_pct"]) for x in r["data"]] == [("다온저축은행", 3.05), ("가람은행", 2.65), ("나래은행", 2.4)]  # fmt: skip
    assert r["asof"] == P.ASOF and "기준일 2026-12-04" in r["summary"] and "금융감독원" in r["source"]["origin"]
    best = call(db, "search_bank_products", kind="deposit", months=12, sort="max")["data"][0]
    assert (best["company"], best["max_rate_pct"]) == ("나래은행", 3.15)
    assert call(db, "search_bank_products", kind="saving", bank="없는은행")["data"] == []


def test_fund_risk_grade_means_not_riskier(db):
    r = call(db, "search_funds", max_risk_grade=4)
    assert {x["risk_grade"] for x in r["data"]} == {4, 5} and r["asof"] == "2026-11-30"


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("search_bank_products", {}),
        ("search_bank_products", {"kind": "loan"}),
        ("search_bank_products", {"kind": "deposit", "limit": 21}),
        ("search_bank_products", {"kind": "deposit", "months": 7}),
        ("search_bank_products", {"kind": "deposit", "sort": "name; DROP TABLE products"}),
        ("search_bank_products", {"kind": "deposit", "where": "1=1"}),
        ("search_funds", {"max_risk_grade": 7}),
    ],
)
def test_arguments_are_whitelisted(db, name, args):
    assert "error" in call(db, name, **args)


def test_sql_in_values_is_data(db):
    assert call(db, "search_bank_products", kind="deposit", bank="' OR 1=1 --")["data"] == []
    assert call(db, "search_funds", keyword="%")["data"] == []
    assert counts(db) == [4, 7, 3]


def test_without_data(tmp_path):
    for name, args in (("search_bank_products", {"kind": "deposit"}), ("search_funds", {})):
        r = call(tmp_path / "없음.db", name, **args)
        assert r["data"] == [] and "수집되지 않았습니다" in r["summary"] and r["asof"] == ""


# ── 답변 ────────────────────────────────────────────────────────────────
def ask(tmp_path, script, q="1년 정기예금 금리 높은 곳"):
    s = make_searcher(tmp_path)
    P.build(tmp_path / "products.db")
    r = finance_doc_agent(FakeLLMClient(script), ChatConfig(data_dir=tmp_path), s).run(
        CTX, [{"role": "user", "content": q}]
    )
    s.store.close()
    return r


FIND = tool_turn(("search_bank_products", {"kind": "deposit", "months": 12}))


def test_answer_gets_asof_and_source_by_code(tmp_path):
    r = ask(tmp_path, [FIND, text_turn("다온저축은행 든든 예금이 기본금리 연 3.05%입니다.")])
    assert (
        r.check == "ok" and "※ 기준일 2026-12-04" in r.answer and "금융상품통합비교공시시스템(금융감독원)" in r.answer
    )


def test_wrong_rate_is_caught(tmp_path):
    good = "다온저축은행 든든 예금이 연 3.05%입니다."
    r = ask(tmp_path, [FIND, text_turn("연 3.5%입니다."), text_turn(good)])
    assert r.check == "regenerated" and r.answer.startswith(good)


def test_eval_questions_are_answerable(db):
    assert len(P.QUESTIONS) == 10
    for q, tool, args, numbers, asof in P.QUESTIONS:
        r = call(db, tool, **args)
        values = {v for row in r["data"] for v in row.values()}
        assert set(numbers) <= values and r["asof"] == asof, q
        assert choose_path(q) == "agent", q
