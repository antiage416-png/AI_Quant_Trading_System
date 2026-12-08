"""B5-B: 예금·적금 실시간 조회(저장하지 않음), 펀드 자료, 조회 도구."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from rag_fakes import make_searcher

from qchat.app import finance_doc_agent, finance_service
from qchat.cli import main as cli
from qchat.config import ChatConfig
from qchat.engine import nostore
from qchat.engine.context import ServerContext
from qchat.engine.route import choose_path, is_product_question
from qchat.engine.tools import execute
from qchat.eval import products as P
from qchat.llm.base import ToolCall
from qchat.llm.fake import FakeLLMClient, text_turn, tool_turn
from qchat.products import collect as C
from qchat.products.store import ProductStore
from qchat.store import ChatStore
from qchat.tools.finance import build_registry

CTX = ServerContext.for_bot("u", "s", "finance")
TODAY = P.asof_of(P.TODAY)
RAW = json.loads(P.FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def db(tmp_path):
    P.build(tmp_path / "products.db")
    return tmp_path / "products.db"


def rag(tmp_path):
    (tmp_path / "rag").mkdir()
    return make_searcher(tmp_path / "rag")


def call(db, name, fetch=P.fake_fetch, **args):
    return execute(build_registry(lambda: None, db, fetch), CTX, ToolCall("1", name, args))


def counts(db):
    s = ProductStore(db, readonly=True)
    out = [s.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("products", "rates", "funds")]
    s.close()
    return out


# ── 수집 ────────────────────────────────────────────────────────────────
def test_collect_twice_has_no_duplicates(db):
    first = counts(db)
    P.build(db)
    assert counts(db) == first == [0, 0, 3]  # 예·적금은 파일에 없다


def test_all_pages_are_read():
    def fetch(kind, group, page):
        base = {"fin_co_no": "A", "fin_prdt_cd": f"{kind}{page}", "kor_co_nm": "은행", "fin_prdt_nm": f"상품{page}"}
        rate = {"fin_co_no": "A", "fin_prdt_cd": f"{kind}{page}", "save_trm": "12", "intr_rate": page}
        return {"result": {"err_cd": "000", "max_page_no": "3", "baseList": [base], "optionList": [rate]}}

    s = C.fetch_products(fetch, ["020000"], ["deposit"])
    assert s.search_products("deposit")[0] == 3 and s.search_products("saving")[0] == 0
    s.close()


def test_rates_cannot_be_written_to_a_file(db):
    s = ProductStore(db)
    with pytest.raises(ValueError, match="저장하지 않습니다"):
        s.replace_products("deposit", "020000", [], [], "2026-12-08T00:00:00+00:00")
    s.close()


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ({"result": {"err_cd": "010", "err_msg": "미등록 인증키"}}, "미등록"),
        ({"result": {"err_cd": "000", "baseList": [{}]}}, "읽지 못"),
        ([], "읽지 못"),
    ],
)
def test_failed_lookup_is_reported_not_invented(db, body, why):
    r = call(db, "search_bank_products", fetch=lambda: lambda k, g, p: body, kind="deposit")
    assert r["data"] == [] and why in r["summary"] and r["asof"] == ""


def test_only_the_asked_kind_is_fetched(db):
    seen, real = [], P.fake_fetch()

    def spy(kind, group, page):
        seen.append(kind)
        return real(kind, group, page)

    call(db, "search_bank_products", fetch=lambda: spy, kind="saving")
    assert set(seen) == {"saving"}


def test_key_never_appears_in_errors(monkeypatch):
    key = "abcdef0123456789" * 2
    monkeypatch.setenv(C.KEY_ENV, key)

    def boom(url, timeout):
        assert key in url and url.startswith("https://")
        raise urllib.error.HTTPError(url, 500, "x", {}, io.BytesIO())

    monkeypatch.setattr(C.urllib.request, "urlopen", boom)
    with pytest.raises(C.CollectError) as e:
        C.api_fetch(C.load_products_config())("deposit", "020000", 1)
    assert key not in str(e.value) and e.value.__suppress_context__


def test_missing_key(monkeypatch):
    monkeypatch.setenv(C.KEY_ENV, "")
    with pytest.raises(C.CollectError, match=C.KEY_ENV):
        C.api_fetch({})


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
    assert r["asof"] == TODAY and TODAY in r["summary"] and "금융감독원" in r["source"]["origin"]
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
    assert counts(db) == [0, 0, 3]


def test_without_data(tmp_path):
    r = call(tmp_path / "없음.db", "search_funds")
    assert r["data"] == [] and "수집되지 않았습니다" in r["summary"] and r["asof"] == ""
    r = call(tmp_path / "없음.db", "search_bank_products", fetch=None, kind="deposit")
    assert r["data"] == [] and "조회하지 못했습니다" in r["summary"]


# ── 답변 ────────────────────────────────────────────────────────────────
def ask(tmp_path, script, q="1년 정기예금 금리 높은 곳"):
    s = make_searcher(tmp_path)
    P.build(tmp_path / "products.db")
    r = finance_doc_agent(FakeLLMClient(script), ChatConfig(data_dir=tmp_path), s, P.fake_fetch).run(
        CTX, [{"role": "user", "content": q}]
    )
    s.store.close()
    return r


FIND = tool_turn(("search_bank_products", {"kind": "deposit", "months": 12}))


def test_answer_gets_asof_and_source_by_code(tmp_path):
    r = ask(tmp_path, [FIND, text_turn("다온저축은행 든든 예금이 기본금리 연 3.05%입니다.")])
    assert r.check == "ok" and f"※ 기준일 {TODAY}" in r.answer and "금융상품통합비교공시시스템(금융감독원)" in r.answer


def test_wrong_rate_is_caught(tmp_path):
    good = "다온저축은행 든든 예금이 연 3.05%입니다."
    r = ask(tmp_path, [FIND, text_turn("연 3.5%입니다."), text_turn(good)])
    assert r.check == "regenerated" and r.answer.startswith(good)


def test_eval_questions_are_answerable(db):
    assert len(P.QUESTIONS) == 10
    for q, tool, args, numbers, asof in P.QUESTIONS:
        r = call(db, tool, **args)
        values = {v for row in r["data"] for v in row.values()}
        assert set(numbers) <= values and r["asof"] == P.asof_of(asof), q
        assert choose_path(q) == "agent" and is_product_question(q), q


# ── 저장하지 않음 ───────────────────────────────────────────────────────
@pytest.mark.parametrize("mode", ["fixed", "agent", "auto"])
def test_rates_never_reach_disk(tmp_path, monkeypatch, mode):
    """약관 제9조 3항: 화면에는 보이지만 chat.db 등 어떤 파일에도 금리·상품 이름이 남지 않는다."""
    monkeypatch.setenv(C.KEY_ENV, "k" * 32)
    monkeypatch.setattr("qchat.app.api_fetch", lambda cfg: P.fake_fetch())
    searcher, store = rag(tmp_path), ChatStore(tmp_path / "chat.db")
    # 첫 답은 틀린 금리라 검사에 걸린다 → 위반 문구(trace)에도 남으면 안 된다
    script = [FIND, text_turn("든든 예금은 연 3.77%입니다."), text_turn("다온저축은행 든든 예금이 연 3.05%입니다.")]
    svc = finance_service(FakeLLMClient(script), ChatConfig(data_dir=tmp_path, finance_mode=mode), store, searcher)
    r = svc.ask("u", "finance", "1년 정기예금 금리 높은 곳 알려줘")
    assert r.status == "ok" and "3.05%" in r.answer
    saved = store.messages("u", r.session_id)[-1]
    assert saved["content"] == nostore.PLACEHOLDER
    assert saved["content"] and r.recorder.tool_calls[0]["name"] == "search_bank_products"
    store.close()
    searcher.store.close()
    blob = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    for secret in ("3.05", "3.77", "다온저축은행", "든든 예금"):
        assert secret.encode() not in blob and json.dumps(secret).strip('"').encode() not in blob, secret


def test_fixed_mode_without_key_stays_fixed(tmp_path, monkeypatch):
    monkeypatch.setenv(C.KEY_ENV, "")
    s, store = rag(tmp_path), ChatStore(tmp_path / "chat.db")
    assert finance_service(FakeLLMClient([]), ChatConfig(data_dir=tmp_path), store, s).router is None
    store.close()
    s.store.close()


def test_rates_command_prints_only(monkeypatch, capsys):
    monkeypatch.setattr(C, "api_fetch", lambda cfg: P.fake_fetch())
    assert cli(["rates", "deposit"]) == 0
    out = capsys.readouterr().out
    assert "다온저축은행" in out and "금융감독원" in out


def test_ui_shows_live_answer(tmp_path, monkeypatch):
    from test_qchat_finance import open_app

    monkeypatch.setenv(C.KEY_ENV, "k" * 32)
    monkeypatch.setattr("qchat.app.api_fetch", lambda cfg: P.fake_fetch())
    s = rag(tmp_path)
    at = open_app(tmp_path, s, [FIND, text_turn("다온저축은행 든든 예금이 기본금리 연 3.05%입니다.")])
    at.chat_input[0].set_value("1년 정기예금 금리 높은 곳 알려줘").run()
    assert not at.exception
    assert any("3.05%" in m.value for c in at.chat_message for m in c.markdown)  # 저장은 안 했지만 화면에는 보인다
    s.store.close()
