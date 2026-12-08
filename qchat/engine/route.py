"""금융 상담 경로 분류 (finance.mode=auto): 단순 정의는 fixed, 비교·계산·다단계는 agent.

LLM 을 부르지 않는 규칙이다 — 분류에 시간과 비용을 쓰면 경로를 나누는 뜻이 없다.
"""

from __future__ import annotations

import re

_AGENT = re.compile(
    r"차이|비교|구분|(?:어떻게|근본적으로|뭐가|서로)\s*(?:달라|다르|다른)|같은\s*(?:건|거)|나아.*나아|\bvs\b|대비|다른\s*(?:점|거|건|가|데)|뭐가\s*(?:더|달라|다르|나|좋|유리)|어느\s*(?:게|것|쪽)|어떤\s*게\s*(?:더|나)"
    r"|중에\s*(?:뭐|어|이자|더|무엇)|둘\s*(?:다|중)|장단점"  # 비교
    r"|계산|복리|적립|모으면|모이|굴리면|환산"
    r"|\d\s*(?:원|만|억|천|%|퍼센트|년|개월).*(?:얼마|몇\s*(?:%|퍼센트|년|원|배))"  # 계산
    r"|(?:그리고|각각|단계별|순서대로|하고\s*나서)",  # 다단계
    re.I,
)


def choose_path(question: str) -> str:
    many = question.count("?") >= 2
    return "agent" if many or _AGENT.search(question) else "fixed"
