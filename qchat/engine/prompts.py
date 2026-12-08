"""봇별 시스템 프롬프트. qchat/prompts/<봇>.md 파일이다. 캐시가 깨지지 않게 시각 등 변하는 값을 넣지 않는다."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


@functools.lru_cache(maxsize=8)
def system(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def version(text: str) -> str:
    """프롬프트 버전 = 글의 해시 앞 12자. messages 에 기록한다."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def force_final(question: str) -> str:
    return f"이제 도구를 쓸 수 없다. 지금까지 받은 도구 결과만으로 아래 질문에 최종 답변을 써라.\n[질문]\n{question}"


def compose(question: str, docs: str) -> str:
    return (
        "고른 문서의 원문이다. 이 원문과 앞의 계산 결과만으로 최종 답변을 써라. 인용은 아래 번호만 쓴다.\n"
        f"[질문]\n{question}\n\n[참고 문서]\n{docs}"
    )


def regenerate(violations: list[str], question: str) -> str:
    return (
        "방금 답변은 다음 규칙을 어겼다: "
        + "; ".join(violations)
        + f"\n규칙을 지켜 답변 전체를 다시 써라. 수정했다는 말은 하지 않는다.\n[질문]\n{question}"
    )
