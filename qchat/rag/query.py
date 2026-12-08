"""질의 처리: 형태소 토큰화, 정규화, 동의어 확장 (PRD §5.2)."""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path

_KEEP = {"NNG", "NNP", "NNB", "NR", "XR", "VV", "VA", "SL", "SN", "SH", "W_SERIAL"}
# 뜻이 없는 질문 말투·의존 명사. 검색어에서만 뺀다.
_STOP = {
    *(
        "것",
        "수",
        "거",
        "게",
        "뭐",
        "무엇",
        "좀",
        "때",
        "등",
        "중",
        "더",
        "하",
        "되",
        "있",
        "없",
        "알",
        "주",
        "같",
        "보",
    ),
    *(
        "알리",
        "궁금",
        "설명",
        "질문",
        "뜻",
        "의미",
        "말",
        "얘기",
        "이야기",
        "어떻",
        "어떠하",
        "그렇",
        "이렇",
        "싶",
        "가르치",
    ),
}


@functools.lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def tokenize(text: str) -> list[str]:
    """명사·용언 어간·영문·숫자만. 영문은 소문자로."""
    return [t.form.lower() for t in _kiwi().tokenize(text) if t.tag.split("-")[0] in _KEEP]


def query_tokens(text: str) -> list[str]:
    toks = tokenize(text)
    return [t for t in toks if t not in _STOP] or toks


def normalize(query: str) -> str:
    q = re.sub(r"[?!~…ㅋㅎㅠㅜ]+", " ", query)
    q = re.sub(
        r"(?:이|가|은|는|란|이란)?\s*(?:뭐야|뭔가요|뭐예요|뭐죠|뭔데|뭐임|무엇인가요|무엇이야)\s*$", "", q.strip()
    )
    return re.sub(r"\s+", " ", q).strip() or query.strip()


class Synonyms:
    def __init__(self, groups: list[list[str]]):
        self.groups = groups
        self._pat = [(re.compile(self._regex(t), re.I), i) for i, g in enumerate(groups) for t in g]

    @classmethod
    def load(cls, path: Path) -> Synonyms:
        return cls(json.loads(path.read_text(encoding="utf-8"))["groups"])

    @staticmethod
    def _regex(term: str) -> str:
        e = re.escape(term).replace(r"\ ", r"\s*")
        head = r"(?<![A-Za-z0-9])" if term[0].isascii() else r"(?<![가-힣])"
        tail = r"(?![A-Za-z0-9])" if term[-1].isascii() else ""
        return head + e + tail

    def expansions(self, query: str, max_groups: int = 4) -> list[str]:
        """질문에 나온 용어의 다른 이름들(이미 질문에 있는 것은 뺀다). 긴 용어를 먼저 보고 겹치는 짧은 용어는 무시한다."""
        hits: list[tuple[int, int, int]] = []
        found = [(m.start(), m.end(), i) for p, i in self._pat for m in p.finditer(query)]
        for s, e, i in sorted(found, key=lambda x: x[0] - x[1]):
            if not any(s < e2 and s2 < e for s2, e2, _ in hits):
                hits.append((s, e, i))
        out, seen = [], set()
        for _, _, i in sorted(hits)[:max_groups]:
            for t in self.groups[i]:
                if i not in seen and t.lower() not in query.lower():
                    out.append(t)
            seen.add(i)
        return out

    def group_of(self, term: str) -> list[str]:
        t = re.sub(r"\s+", "", term).lower()
        return next((g for g in self.groups if any(re.sub(r"\s+", "", x).lower() == t for x in g)), [])
