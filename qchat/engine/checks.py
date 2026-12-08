"""출력 검사 (PRD §6). 공통: 종목 권유 문구(config/guard_patterns.json). 인용 검사는 citations.py."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import qts.config as qts_config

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
    citable: set[int] | None = None  # 인용해도 되는 번호(None = 모두). 원문을 본 문서만 인용하게 한다


@dataclass
class CheckResult:
    ok: bool
    violations: list[str] = field(default_factory=list)
    safe_answer: str = SAFE_ANSWER  # 재생성도 실패하면 대신 보여 줄 글


class OutputChecker(Protocol):
    def check(self, answer: str, evidence: Evidence) -> CheckResult: ...


@functools.lru_cache(maxsize=1)
def _solicit_patterns() -> list[re.Pattern]:
    raw = json.loads((qts_config.CONFIG_DIR / "guard_patterns.json").read_text(encoding="utf-8"))
    return [re.compile(p.replace("{NOT_NEGATED}", raw["not_negated"])) for p in raw["solicitation"]]


def find_solicitation(text: str) -> str | None:
    for p in _solicit_patterns():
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
