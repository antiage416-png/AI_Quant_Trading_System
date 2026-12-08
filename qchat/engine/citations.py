"""인용 파싱과 검사 (PRD §5.3, §6): [n] 범위, 인용 없는 수치 문장, 바뀌는 정보 부기."""

from __future__ import annotations

import re

from .checks import CheckResult, Evidence, find_solicitation
from .context import Chunk

_CITE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?!\[\d)")  # "…입니다. [1]" 의 [1] 은 앞 문장에 붙인다
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)]|#{1,6})\s+")
# 숫자처럼 보이지만 수치 주장이 아닌 것: 지수·시장 이름, 통화 지표, 결제 표기, 순서
_NAMES = re.compile(
    r"(?:코스피|코스닥|KOSPI|KOSDAQ|KRX)\s*\d+|S&P\s*500|나스닥\s*100|니케이\s*225|T\s*\+\s*\d|제?\d\s*금융권"
    r"|\d\s*가지|\d\s*단계|\d\s*대\s+|[A-Za-z]\d+|\d+[A-Za-z]{2,}|①|②|③",
    re.I,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
NO_ANSWER = re.compile(
    r"확인되지 않|찾지 못|찾을 수 없|자료에 없|자료가 없|나와 있지 않|권유(?:해 드릴|할) 수 없|권해 드릴 수 없|추천해 드릴 수 없"
)

SAFE_UNGROUNDED = (
    "자료에서 근거를 확인한 답변을 만들지 못했습니다. 질문을 조금 더 구체적으로 바꿔 주시거나, "
    "금융감독원·한국거래소·국세청 같은 공식 기관의 안내를 확인해 주세요."
)


def cited_numbers(text: str) -> list[int]:
    """답변에 나온 인용 번호(처음 나온 순서, 중복 없음)."""
    out: list[int] = []
    for m in _CITE.finditer(text):
        for n in (int(x) for x in m.group(1).split(",")):
            if n not in out:
                out.append(n)
    return out


def doc_citations(answer: str, chunks: list[Chunk]) -> list[dict]:
    """출처 목록: 실제로 인용한 문서만."""
    return [
        {"type": "doc", "n": n, "id": c.id, "title": c.title, "section": c.section, "asof": c.known_date}
        for n in sorted(cited_numbers(answer))
        if 1 <= n <= len(chunks)
        for c in [chunks[n - 1]]
    ]


def numbers_in(text: str) -> set[str]:
    """수치로 볼 숫자들(쉼표 제거). 인용 번호·목록 번호·이름에 든 숫자는 뺀다."""
    body = _NAMES.sub(" ", _CITE.sub(" ", text))
    body = "\n".join(_LIST_MARK.sub("", x) for x in body.split("\n"))
    return {m.group(0).replace(",", "").rstrip(".") for m in _NUMBER.finditer(body)}


def sentences(answer: str) -> list[str]:
    """인용을 검사할 단위. 표는 바로 아래 줄까지 한 덩어리로 본다."""
    out: list[str] = []
    table: list[str] = []
    for line in answer.split("\n"):
        if line.lstrip().startswith("|"):
            table.append(line)
            continue
        if table:
            if not line.strip():  # 표와 설명 사이의 빈 줄은 건너뛴다
                continue
            block, table = "\n".join(table), []
            if _CITE.search(block) or not _CITE.search(line):
                out.append(block)
            else:
                out.append(f"{block}\n{line}")
                continue
        if line.strip():
            out += [s for s in _SPLIT.split(_LIST_MARK.sub("", line).strip()) if s.strip()]
    if table:
        out.append("\n".join(table))
    return out


def uncited_number_sentences(answer: str, question: str = "") -> list[str]:
    allowed = numbers_in(question)  # 질문에 있던 숫자를 되풀이하는 것은 새 주장이 아니다
    return [s for s in sentences(answer) if numbers_in(s) - allowed and not _CITE.search(s)]


class FinanceChecker:
    """금융 상담 답변 검사. 문서가 없으면 새 숫자와 인용을 모두 막는다."""

    @staticmethod
    def wrong_citations(answer: str, evidence: Evidence) -> str:
        n = len(evidence.chunks)
        allowed = set(range(1, n + 1)) if evidence.citable is None else evidence.citable
        wrong = [c for c in cited_numbers(answer) if c not in allowed]
        return f"참고 문서에 없는 인용 번호 {wrong} (쓸 수 있는 번호: {sorted(allowed)})" if wrong else ""

    def check(self, answer: str, evidence: Evidence) -> CheckResult:
        bad: list[str] = []
        hit = find_solicitation(answer)
        if hit:
            bad.append(f"종목 매수·매도 권유로 읽히는 문구: {hit!r}")
        n, cites = len(evidence.chunks), cited_numbers(answer)
        wrong = self.wrong_citations(answer, evidence)
        if wrong:
            bad.append(wrong)
        missing = uncited_number_sentences(answer, evidence.question)
        if missing and n:
            bad.append("인용 번호 없이 숫자를 쓴 문장: " + " / ".join(s[:60] for s in missing[:3]))
        elif missing:
            bad.append("참고 문서가 없는데 숫자를 씀: " + " / ".join(s[:60] for s in missing[:3]))
        elif n and not cites and not NO_ANSWER.search(answer):
            bad.append("인용 번호가 하나도 없음")
        if not bad:
            return CheckResult(True)
        return CheckResult(False, bad) if hit else CheckResult(False, bad, SAFE_UNGROUNDED)


_YEAR = re.compile(r"(20\d\d)년\s*기준")


def basis(c: Chunk) -> str:
    """'○○ 기준' — 문서 기준일, 없으면 본문에 적힌 연도."""
    if c.known_date:
        return f"{c.known_date} 기준"
    years = sorted(set(_YEAR.findall(c.text)))
    return f"{years[-1]}년 기준" if years else "기준일이 확인되지 않은 자료"


def volatile_note(answer: str, evidence: Evidence) -> str:
    """바뀌는 정보(volatile)를 인용했으면 답변 끝에 코드로 덧붙인다."""
    used = [(n, evidence.chunks[n - 1]) for n in sorted(cited_numbers(answer)) if 1 <= n <= len(evidence.chunks)]
    by: dict[str, list[int]] = {}
    for n, c in used:
        if c.volatile:
            by.setdefault(basis(c), []).append(n)
    if not by:
        return ""
    parts = [f"{''.join(f'[{n}]' for n in ns)} {b}" for b, ns in by.items()]
    return "\n\n※ " + ", ".join(parts) + "이며, 세율·한도·규정은 바뀌었을 수 있으니 최신 내용을 확인하세요."
