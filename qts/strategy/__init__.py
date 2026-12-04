"""전략.

- spec.py    formula DSL 스펙(pydantic, checksum·버전·status) — M2 부터 기본 경로
- signal.py  스펙 → 상태 신호(exit 우선), 사이클 판단 decide(), ML combine 자리
- validate.py  백테스트 → 합격 판정 → approved 저장
- legacy.py  (구) local-py 스펙(strategies/legacy/) — M0 사이클 대조·공격 모드용. 아래 이름은 이전 호환으로 유지
"""

from .legacy import (
    SIGNAL_SCORE_SCALE,
    STRATEGY_DIR,
    apply_to_signal,
    apply_to_symbols,
    available,
    evaluate_rules,
    load,
)

__all__ = [
    "SIGNAL_SCORE_SCALE",
    "STRATEGY_DIR",
    "apply_to_signal",
    "apply_to_symbols",
    "available",
    "evaluate_rules",
    "load",
]
