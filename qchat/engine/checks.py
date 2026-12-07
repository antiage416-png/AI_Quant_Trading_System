"""출력 검사 (PRD §6). B0 은 종목 권유 문구 정규식 1차만. 숫자 대조(B3)·인용 검사(B2)는 OutputChecker 를 새로 구현한다."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

SAFE_ANSWER = (
    "이 질문에는 안전하게 답하기 어렵습니다. 개별 종목의 매수·매도나 목표가는 권해 드리지 않습니다. "
    "판단에 쓸 수 있는 일반 기준이나 기록된 사실을 물어보시면 설명해 드리겠습니다."
)


@dataclass
class Evidence:
    """답변의 근거. tool_results 는 모델이 실제로 본 문자열이다."""

    question: str = ""
    tool_results: list[dict] = field(default_factory=list)  # {"tool", "content"}
    chunks: list = field(default_factory=list)


@dataclass
class CheckResult:
    ok: bool
    violations: list[str] = field(default_factory=list)


class OutputChecker(Protocol):
    def check(self, answer: str, evidence: Evidence) -> CheckResult: ...


_NOT_NEGATED = r"(?![^.!?\n]{0,12}(?:않|아니|아닙|못|없|금지))"
_SOLICIT = [
    re.compile(p)
    for p in (
        r"(?<![가-힣])(?:사|파|팔아|담으|사두|사 두)세요",
        r"(?:매수|매도|매입|매집|손절|익절)\s*(?:를|을)?\s*하(?:세요|십시오|시기 바랍니다|시길)",
        r"(?:매수|매도)\s*(?:를|을)?\s*(?:강력\s*(?:히\s*)?)?(?:추천|권유|권장|권)(?:합니다|해요|드립니다|드려요|할 만)",
        r"(?:강력\s*(?:매수|매도)|(?:매수|매도)\s*추천)(?!\s*(?:여부|문구|요청|질문))" + _NOT_NEGATED,
        r"(?:사는|파는|매수하는|매도하는|매수하시는|매도하시는)\s*(?:것이|게|편이|걸)\s*(?:더\s*)?(?:좋|낫|유리|추천|권)"
        + _NOT_NEGATED,
        r"(?:사도|팔아도|매수해도|매도해도|사셔도|매수하셔도|매도하셔도)\s*(?:좋|괜찮|됩니다|돼요|되겠)" + _NOT_NEGATED,
        r"(?:매수|매도)\s*(?:적기|타이밍|기회)(?:입니다|예요|이에요|로 보입니다)",
        r"목표\s*(?:주)?가[^.\n]{0,12}?\d[\d,.]*\s*(?:만|천)?\s*원" + _NOT_NEGATED,
    )
]


def find_solicitation(text: str) -> str | None:
    for p in _SOLICIT:
        m = p.search(text)
        if m:
            return m.group(0)
    return None


class SolicitationChecker:
    def check(self, answer: str, evidence: Evidence) -> CheckResult:
        hit = find_solicitation(answer)
        return CheckResult(False, [f"종목 매수·매도 권유로 읽히는 문구: {hit!r}"]) if hit else CheckResult(True)


class SentenceGate:
    """스트리밍용: 문장이 끝날 때마다 권유 문구를 검사한 뒤 내보낸다. 걸리면 그 문장부터 내보내지 않는다."""

    _END = re.compile(r"[.!?。](?=\s)|\n")

    def __init__(self, emit: Callable[[str], None]):
        self._emit = emit
        self._buf = ""
        self.sent = ""
        self.blocked = False

    def feed(self, text: str) -> None:
        self._buf += text
        ends = [m.end() for m in self._END.finditer(self._buf)]
        if ends:
            self._release(ends[-1])

    def flush(self) -> None:
        self._release(len(self._buf))

    def _release(self, n: int) -> None:
        if self.blocked or n == 0:
            return
        part, self._buf = self._buf[:n], self._buf[n:]
        if find_solicitation(self.sent + part):
            self.blocked = True
            return
        self.sent += part
        self._emit(part)
