"""투자 비서 출력 검사 (PRD §4.1·§6): 답변의 숫자는 이번 턴 도구 결과(와 질문)에 있어야 한다."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

from .checks import SAFE_ANSWER, CheckResult, Evidence, find_solicitation

_CYCLE_ID = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:\+\d\d:\d\d|Z)?(?:#\d+)?")
_DATES = re.compile(
    r"\d{4}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{1,2}|\d{4}\s*년(?:\s*\d{1,2}\s*월)?(?:\s*\d{1,2}\s*일)?"
    r"|\d{1,2}\s*월\s*\d{1,2}\s*일|\d{1,2}\s*월(?!\s*간)|\d{1,2}:\d\d(?::\d\d)?|\d{1,2}\s*시(?:\s*\d{1,2}\s*분)?|\d{1,2}/\d{1,2}(?!\d)"
)
_LIST = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
_WORDS = re.compile(r"\d+\s*(?:가지|단계|차(?![가-힣]))|S&P\s*500|코스피\s*200|coid-[0-9a-f]+", re.I)
_UNIT = {"조": 10**12, "억": 10**8, "만": 10**4, "천": 10**3, "": 1}
_NUM = re.compile(r"(?<![A-Za-z_])(\d[\d,]*(?:\.\d+)?)\s*(조|억|만|천)?")
_MONEY = re.compile(r"(?:\d[\d,]*(?:\.\d+)?\s*(?:조|억|만|천)\s*)+(?:\d[\d,]*)?")


def _dec(s: str) -> Decimal:
    try:
        return Decimal(s.replace(",", "").rstrip("."))
    except InvalidOperation:
        return Decimal(0)


def _strip(text: str) -> str:
    for p in (_CYCLE_ID, _DATES, _LIST, _WORDS):
        text = p.sub(" ", text)
    return text


def answer_numbers(text: str) -> list[tuple[str, Decimal, Decimal]]:
    """(원문, 값, 허용 오차). 오차 = 표시한 마지막 자리의 절반(반올림 허용)."""
    text, out = _strip(text), []

    def money(m: re.Match) -> str:  # '1,234만 5천' 처럼 이어진 한국식 금액은 하나의 값
        total, step = Decimal(0), Decimal(1)
        for n in _NUM.finditer(m.group(0)):
            unit = Decimal(_UNIT[n.group(2) or ""])
            decimals = len(n.group(1).partition(".")[2])
            total, step = total + _dec(n.group(1)) * unit, unit / 10**decimals
        out.append((m.group(0).strip(), total, step / 2))
        return " "

    for m in _NUM.finditer(_MONEY.sub(money, text)):
        raw = m.group(1).rstrip(",")
        decimals = len(raw.partition(".")[2])
        # 소수는 반올림을 허용하고 정수는 ±0.5(예: 12.3% → 12%)
        out.append((raw, _dec(raw), Decimal(1) / 10**decimals / 2))
    return out


def source_numbers(texts: list[str]) -> set[Decimal]:
    found: set[Decimal] = set()
    for t in texts:
        clean = _CYCLE_ID.sub(" ", t)
        found |= {_dec(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", clean)}
        found |= {v for _, v, _ in answer_numbers(t)}
    return found


def unsupported_numbers(answer: str, sources: list[str]) -> list[str]:
    known = source_numbers(sources)
    return [raw for raw, v, tol in answer_numbers(answer) if not any(abs(v - abs(k)) <= tol for k in known)]


def tool_data(evidence: Evidence) -> list[dict]:
    out = []
    for r in evidence.tool_results:
        try:
            d = json.loads(r["content"])
        except ValueError:
            continue
        if isinstance(d, dict) and "error" not in d:
            out.append({"tool": r["tool"], **d})
    return out


_SHAP = re.compile(r"SHAP|기여(?:도|값|했|한)|예측을\s*(?:높|낮|올|내)", re.I)
_FILLED = re.compile(r"갭[^.\n]{0,20}메[워우]")
_COLUMNS = 6


def _table(rows: list[dict]) -> str:
    cols = [k for k, v in rows[0].items() if not isinstance(v, dict | list)][:_COLUMNS]
    cell = lambda v: "" if v is None else str(v).replace("|", "/")  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    return "\n".join(lines + ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows[:10]])


def raw_answer(evidence: Evidence) -> str:
    """숫자를 확인하지 못했을 때: 모델의 글 대신 도구 결과를 그대로 보여 준다."""
    parts = ["답변에서 확인되지 않은 내용이 있어, 조회한 결과를 그대로 보여 드립니다."]
    for r in tool_data(evidence):
        parts.append(f"**{r['tool']}** — {r.get('summary', '')}")
        data = r.get("data")
        lists = [data] if isinstance(data, list) else [v for v in (data or {}).values() if isinstance(v, list)]
        table = next((x for x in lists if x and isinstance(x[0], dict)), None)
        if table:
            parts.append(_table(table))
    if len(parts) == 1:
        return "기록을 조회해 확인한 답변을 만들지 못했습니다. 종목이나 기간을 넣어 다시 물어봐 주세요."
    text = "\n\n".join(parts)
    return SAFE_ANSWER if find_solicitation(text) else text


class AdvisorChecker:
    def check(self, answer: str, evidence: Evidence) -> CheckResult:
        bad: list[str] = []
        hit = find_solicitation(answer)
        if hit:
            bad.append(f"종목 매수·매도 권유로 읽히는 문구: {hit!r}")
        sources = [r["content"] for r in evidence.tool_results] + [evidence.question]
        wrong = unsupported_numbers(answer, sources)
        if wrong:
            bad.append(f"도구 결과에 없는 숫자: {', '.join(wrong[:5])} (도구 결과에 있는 숫자만 쓰거나 숫자를 뺄 것)")
        ids = [
            r["data"]["cycle_id"]
            for r in tool_data(evidence)
            if r["tool"] == "explain_signal" and isinstance(r.get("data"), dict) and r["data"].get("cycle_id")
        ]
        if ids and not any(i in answer for i in ids):
            bad.append(f"이유를 설명하면서 cycle_id 를 적지 않음(예: {ids[-1]})")
        if _SHAP.search(answer) and "판단 요인" not in answer:
            bad.append("모델 설명을 하면서 '모델 판단 요인'이라는 말을 쓰지 않음")
        if _FILLED.search(answer) and "사후 판정" not in answer:
            bad.append("갭이 메워졌다고 하면서 '사후 판정'이라고 밝히지 않음")
        if not bad:
            return CheckResult(True)
        return CheckResult(False, bad, raw_answer(evidence))
